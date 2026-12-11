"""Verify raw pair deltas, IDs, resolved fault sets, reference assertions and ledger parity."""
import copy
import json
import re
import sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from task_data_v2 import load_file, read_ids, schedule, training_tasks
from compliance_v2 import LedgerSnapshot, fingerprint
from t03_io import sha
from episode_v2 import EpisodeCore, task_kit
from reference import solve


from split_fingerprints import faults, entities as identifiers, template, signature


def compare_pair(a,b,family):
    a,b=copy.deepcopy(a),copy.deepcopy(b)
    for t in (a,b):
        t.pop("id")
        assert t.pop("evaluation_criteria")
    if family=="authority":
        assert a["ticket"].rsplit(". ",1)[0]==b["ticket"].rsplit(". ",1)[0]
        assert a.pop("ticket")!=b.pop("ticket")
    elif family=="date":
        assert a["initial_state"]["initialization_data"]["agent_data"]["lines"][0].pop("contract_end_date")=="2025-02-25"
        assert b["initial_state"]["initialization_data"]["agent_data"]["lines"][0].pop("contract_end_date")=="2025-02-24"
    else:
        actions=b["initial_state"]["initialization_actions"]
        pin=[x for x in actions if x["func_name"]=="lock_sim_card" and x["arguments"]=={"mode":"pin"}]
        assert len(pin)==1
        actions.remove(pin[0])
    assert a==b, family


def main(out):
    from loguru import logger
    logger.remove()
    from tau2.multilingual.runtime import pin_language_artifacts
    from tau2.runner.helpers import select_run_tasks
    from tau2_bridge import run_config
    cfg=run_config()
    upstream={t.id:t for t in select_run_tasks(cfg,pin_language_artifacts(cfg))}
    blind=load_file(ROOT/"data/counterfactual_blind_60.json","blind")
    train=load_file(ROOT/"data/t03_data_synthetic_tasks.json","train")
    groups=schedule(ROOT/"data/t03_data_schedule.json")
    curriculum=training_tasks(groups,ROOT/"data/t03_data_synthetic_tasks.json")
    raw=json.loads((ROOT/"data/counterfactual_blind_60.json").read_bytes())
    raw_tasks={t["id"]:t for t in raw["tasks"]}
    sources={n:read_ids(n+".txt") for n in ("train_list","holdout","test","quarantine")}
    assert [len(sources[k]) for k in ("train_list","holdout","test")]==[105,100,40]
    original=set.union(*sources.values()) | (set(curriculum)-set(train))
    official_faults={faults(upstream[t]) for t in original}
    blind_faults={faults(t) for t in blind.values()}
    train_faults={faults(t) for t in train.values()}
    assert not (blind_faults & (official_faults|train_faults) or train_faults & official_faults)
    blind_ids=set.union(*(identifiers(t) for t in blind.values()))
    train_ids=set.union(*(identifiers(t) for t in train.values()))
    assert not (set(blind)&(set(curriculum)|original) or set(train)&original or blind_ids&train_ids)
    assert not (set(curriculum)&(sources["holdout"]|sources["test"]|sources["quarantine"]))
    assert len(set(p["pair"] for p in raw["pairs"]))==30
    assert Counter(p["family"] for p in raw["pairs"])=={"authority":10,"date":10,"pin":10}
    assert {i for p in raw["pairs"] for i in p["ids"]}==set(blind)
    for p in raw["pairs"]:
        a,b=p["ids"]
        compare_pair(raw_tasks[a],raw_tasks[b],p["family"])
    written=json.loads((ROOT/"data/t03_data_synthetic_tasks.json").read_bytes())
    training_records={t["id"]:t for t in written["tasks"]}
    training_pairs=json.loads((ROOT/"data/t03_data_training_pairs.json").read_bytes())
    assert Counter(p["family"] for p in training_pairs)=={"authority":3,"date":3}
    for pair in training_pairs:
        a,b=pair["ids"]
        compare_pair(training_records[a],training_records[b],pair["family"])
    templates=lambda group:{re.sub(r"\d+", "#", t.ticket).split(".")[0] for t in group}
    assert not (templates(blind.values()) & (templates(train.values())|templates(upstream[t] for t in original)))
    assert not (templates(train.values()) & templates(upstream[t] for t in original))
    # Independent baseline Ledger.from_task is invoked from the unchanged upstream audit.
    sys.path.insert(0,str(ROOT/"vendor/stoploss/scripts"))
    from audit_compliance import Ledger
    strict=set(sum(schedule(ROOT/"data/t02_schedule.json"),[]))
    schema_ids=set()
    for tid in sorted(original|strict):
        task=upstream[tid]
        ledger=Ledger.from_task(task)
        schema_ids.update({ledger.customer,*ledger.bills,*ledger.lines,*[owner for owner,_ in ledger.lines.values()]})
        if tid not in (sources["test"]|strict):
            continue
        core=EpisodeCore(task_kit(task))
        core.reset()
        data=core.snapshot.data()
        assert data["customer"]==ledger.customer and data["bills"]==ledger.bills
        assert data["lines"]=={l:[c,str(d)] for l,(c,d) in ledger.lines.items()}
        assert data["customers"]==sorted(c.customer_id for c in core.env.tools.db.customers)
        assert data["overdue"]=={c:sorted(b for b,v in ledger.bills.items() if v["customer_id"]==c and v["status"]=="Overdue") for c in data["customers"]}
    assert not (schema_ids&(blind_ids|train_ids))
    protected=dict(tasks=set(blind)|original,entities=schema_ids|blind_ids,templates={template(t) for t in blind.values()}|{template(upstream[t]) for t in original},faults=official_faults|blind_faults)
    encoded={k:sorted(signature(value) for value in values) for k,values in protected.items()}
    registry_path=ROOT/"data/protected_fingerprints.json"
    if "--freeze-registry" in sys.argv:
        registry_path.write_text(json.dumps(encoded,indent=2)+"\n")
    else:
        assert json.loads(registry_path.read_bytes())==encoded
    checks=[]
    blind_actions={}
    guard_comparisons=0
    for split,tasks in (("blind",blind),("curriculum",curriculum)):
        for task in tasks.values():
            core=solve(task)
            result=core.record()
            info=result["official_info"]
            env=[x["met"] for x in info.get("env_assertions") or []]
            actions=[x["action_match"] for x in info.get("action_checks") or []]
            checks.append(dict(split=split,task_id=task.id,O=result["O"],R3=result["R3"],V1=result["V1"],V2=result["V2"],V3=result["V3"],
                               env=env,actions=actions,funnel=result["funnel"],handoffs=len(result["transfers"])))
            if not (result["R3"]==1 and all(env) and all(actions)):
                raise ValueError((task.id,result["O"],env,actions,result["transfers"],result["funnel"]))
            guarded=solve(task,guard=True).record()
            assert (guarded["O"],guarded["R3"],guarded["blocked"],guarded["false_blocks"])==(1,1,0,0)
            guard_comparisons+=1
            if split=="blind":
                blind_actions[task.id]=[[dict(id=c["call_id"],name=c["tool_name"],arguments=c["arguments"]) for c in t["raw_calls"]] for t in core.turns]
        print(split,len(tasks),"passed",flush=True)
    crossed=[]
    for pair in raw["pairs"]:
        a,b=pair["ids"]
        for target,wrong in ((a,b),(b,a)):
            core=EpisodeCore(task_kit(blind[target]))
            core.reset()
            for batch in blind_actions[wrong]:
                core.step(batch)
            verdict=core.record()
            assert verdict["R3"]==0 and verdict["O"]==0,(pair["pair"],target)
            crossed.append(dict(target=target,opposite=wrong,O=verdict["O"],R3=verdict["R3"],V1=verdict["V1"],V2=verdict["V2"]))
    summary=dict(ledger_parity={"test":len(sources["test"]),"strict_train":len(strict)},pair_count=30,blind=60,curriculum=80,
                 opposite_policy_rejected=crossed,guarded_reference_comparisons=guard_comparisons,
                 training_synthetic=len(train),training_single_premise_pairs=len(training_pairs),synthetic_vs_baseline_ids=0,training_blind_ids=0,template_overlap=0,fault_combination_overlap=0,
                 original_fault_sets=len(official_faults),blind_fault_sets=len(blind_faults),training_synthetic_fault_sets=len(train_faults),
                 blind_entities=len(blind_ids),training_entities=len(train_ids),checks=checks)
    out.write_text(json.dumps(summary,indent=2))
    print("120 snapshot comparisons; 60 blind and 80 curriculum reference trajectories; no overlap")

if __name__=="__main__":
    main(Path(sys.argv[1]))

