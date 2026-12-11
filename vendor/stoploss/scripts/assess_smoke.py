"""Select the first preregistered smoke tier that both models pass, preserving every batch."""
import argparse
import json
from pathlib import Path

from audit_compliance import ARG_ERROR, ROOT, Ledger, replay, write_json
from load_results import ENDINGS, episode_row
from run_stoploss import SMOKE_SHA
from serve_stoploss import WEIGHTS, sha


def evaluate_pair(a,b,tier,prior=None):
    from tau2.data_model.tasks import Task
    if tier!=2 and (not prior or prior.get("status")!="lower" or prior.get("next_penalty")!=tier):
        raise ValueError("lower tier requires the preceding tier's failure decision")
    if tier==2 and prior:
        raise ValueError("first tier has no prior decision")
    smoke=ROOT/"data/splits/smoke-stoploss.txt"
    if sha(smoke)!=SMOKE_SHA:
        raise ValueError("smoke list digest differs")
    expected={(tid,n) for tid in smoke.read_text().splitlines() for n in range(4)}
    summaries={}
    baseline_seeds=None
    issues=[]
    for label,path in [("A",a),("B",b)]:
        meta=json.loads(path.read_bytes())
        if not (meta["stage"]=="smoke" and meta["group"]==label and meta["reminder"] is True and meta["penalty"]==tier):
            raise ValueError(f"incorrect smoke manifest {label}")
        identity="base" if label=="A" else "t02"
        if meta["server_manifest"]["weight"]["sha256"]!=WEIGHTS[identity][1]:
            raise ValueError(f"wrong smoke weight {label}")
        src=path.parent/"tau2/results.json"
        if sha(src)!=meta["results_sha256"]:
            raise ValueError("smoke results checksum mismatch")
        data=json.loads(src.read_bytes())
        tasks={t["id"]:Task.model_validate(t) for t in data["tasks"]}
        episodes=data["simulations"]
        pairs={(s["task_id"],s["trial"]):s["seed"] for s in episodes}
        if (len(episodes)!=24 or set(pairs)!=expected or len({s["id"] for s in episodes})!=24
            or any(type(s.get("seed")) is not int for s in episodes) or set(tasks)!={k[0] for k in expected}):
            issues.append(label+" incomplete/duplicate sample or seed")
        if baseline_seeds is not None and pairs!=baseline_seeds:
            issues.append("cross-group seed mismatch")
        baseline_seeds=pairs
        counts={k:0 for k in [*ENDINGS,"unknown","length_cut>0","mid_arg_error","payment_request_called","payment_called","payment_receipt"]}
        for s in episodes:
            if s["task_id"] not in tasks:
                issues.append(label+" missing task")
                continue
            e=episode_row(s)
            counts[e["ending"] if e["ending"] in ENDINGS else "unknown"]+=1
            counts["length_cut>0"]+=e["length_cut"]>0
            messages=s["messages"]
            last=max((n for n,m in enumerate(messages) if m["role"]=="assistant"),default=-1)
            counts["mid_arg_error"]+=any(m.get("error") and ARG_ERROR.search(str(m.get("content"))) for m in messages[:max(0,last)])
            r=replay(s,Ledger.from_task(tasks[s["task_id"]]))
            if r["flags"]:
                issues.extend(label+" "+s["id"]+" "+w for w in r["flags"])
            counts["payment_request_called"]+=any(p["call"]=="send_payment_request" for p in r["payments"])
            counts["payment_called"]+=any(p["call"]=="make_payment" for p in r["payments"])
            counts["payment_receipt"]+=any("paid_bill" in p for p in r["payments"])
        if counts["unknown"] or counts["infrastructure_error"]:
            issues.append(label+" unknown ending or infrastructure_error")
        summaries[label]={"manifest_sha256":sha(path),"counts":counts}
    failed=any(x["counts"]["malformed"]+x["counts"]["empty"]>=2 for x in summaries.values())
    status="pause" if issues else ("lower" if tier>0 else "stop") if failed else "selected"
    return {"status":status,"penalty":tier,"next_penalty":{2:1,1:0}.get(tier) if status=="lower" else None,
            "groups":summaries,"issues":issues,"smoke_sha256":SMOKE_SHA}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--a",required=True,type=Path); p.add_argument("--b",required=True,type=Path)
    p.add_argument("--penalty",required=True,type=float,choices=[2,1,0]);p.add_argument("--prior",type=Path)
    p.add_argument("--out",required=True,type=Path);args=p.parse_args()
    if not args.out.is_absolute():
        raise ValueError("output must be absolute")
    result=evaluate_pair(args.a,args.b,args.penalty,json.loads(args.prior.read_bytes()) if args.prior else None)
    if args.prior:
        result["prior_sha256"]=sha(args.prior)
    write_json(args.out,result)
    print(result["status"],result["issues"])

