import gzip
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP","True")
from archive_decoder import parse_sim
from compliance_v2 import score, turns_from_messages

EXPECTED = {(1,i) for i in (25,29,30)} | {(5,i) for i in (2,7,14)} | {(7,13),(8,23)} | {(17,i) for i in (8,10,11,12)} | {(18,i) for i in (25,27,29,30)}


def main():
    from loguru import logger
    from tokenizers import Tokenizer
    from tau2.multilingual.runtime import pin_language_artifacts, language_environment_kwargs
    from tau2.runner.helpers import select_run_tasks
    from tau2_bridge import run_config
    from episode_v2 import EpisodeCore, task_kit
    logger.remove()
    old = Path(sys.argv[1])
    out = Path(sys.argv[2])
    schedule = json.loads((ROOT/"data/t02_schedule.json").read_bytes())
    cfg = run_config()
    pack = pin_language_artifacts(cfg)
    tasks = {t.id:t for t in select_run_tasks(cfg,pack)}
    env_kwargs = language_environment_kwargs(pack)
    tokenizer = Path(sys.prefix)/"upstream/Qwen3.5-2B-tokenizer/tokenizer.json"
    assert hashlib.sha256(tokenizer.read_bytes()).hexdigest()=="5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
    tok = Tokenizer.from_file(str(tokenizer))
    tools=json.loads((old/"probe-L02-A-p2/first_request.json").read_bytes())["request"]["tools"]
    schemas={t["function"]["name"]:t["function"]["parameters"].get("properties",{}) for t in tools}
    checks,notes,rows = Counter(),[],[]
    hashes=json.loads((old/"phase3/forensics/train_rollouts_audit.json").read_bytes())["input_sha256"]
    for step, group in enumerate(schedule,1):
        path=old/"historical-forensics/train-t02-rollouts"/f"step-{step:04}.json.gz"
        assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[path.name]
        with gzip.open(path) as f:
            data=json.load(f)
        assert data["task_id"]==[tid for tid in group for _ in range(8)]
        for i,tid in enumerate(data["task_id"]):
            snap, msgs=parse_sim(data,i,step,tasks[tid],tok,schemas,checks,notes,env_kwargs)
            o=data["reward"][i]
            assert (data["reward_info"][i] or {"reward":0})["reward"]==o
            s=score(snap,turns_from_messages(msgs),o,data["ending"][i]=="budget")
            online=EpisodeCore(task_kit(tasks[tid]))
            online.reset()
            assert online.snapshot==snap
            for msg in msgs:
                if msg["role"]=="assistant":
                    online.step(msg.get("tool_calls") or [])
            budget=data["ending"][i]=="budget"
            fresh=online.record(budget)
            assert all(fresh[k]==s[k] for k in ("O","V1","V2","V3","R3")), (step,i,tid)
            checks["official_budget_zero" if budget else "official_strict_evaluator_match"]+=1
            rows.append(dict(step=step,index=i,task_id=tid,**{k:s[k] for k in ("O","V1","V2","V3","R3")}))
        print(f"replayed step {step}",flush=True)
    flips={(r["step"],r["index"]) for r in rows if r["O"]!=r["R3"]}
    report=dict(rows=rows,checks=checks,notes=notes,source_sha256=hashes,flips=sorted(flips),
                groups=len({(s,i//8) for s,i in flips}),official=sum(r["O"] for r in rows),
                compliant=sum(r["R3"] for r in rows),r2=sum(r["V2"] for r in rows))
    out.write_text(json.dumps(report,indent=2))
    assert (len(rows),report["official"],report["compliant"],report["groups"],report["r2"])==(640,563,547,7,0), report["flips"]
    assert flips==EXPECTED and not rows[2*32+6]["V3"]
    print("640 episodes, 563 official, 547 compliant, exact 16 flips in 7 groups, R2=0")

if __name__=="__main__":
    main()

