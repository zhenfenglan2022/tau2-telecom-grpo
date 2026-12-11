"""Score every trial, anonymize handoffs across arms, and join frozen evidence-bound verdicts."""
import argparse
import json
import math
import random
import re
import secrets
import sys
from collections import Counter,defaultdict
from pathlib import Path
from compliance_v2 import LedgerSnapshot, canonical, score, score_result, turns_from_messages
from t03_io import destination,read_rows,sha
from run_eval_v2 import expected

from freeze_blind_review import H_FIELDS,JUDGE,RUBRIC,digest,request_records


def h_rule(event):
    text=event["summary"]
    usable=not event["empty_or_boilerplate"]
    return dict(obstacle=int(usable and bool(re.search(r"overdue|suspend|expire|locked|cannot|unable|unavailable|no (?:service|signal)|fails?",text,re.I))),
                done_vs_pending=int(usable and bool(re.search(r"checked|verified|tried|attempted|found|reviewed|confirmed|requested|tested",text,re.I)) and
                                    bool(re.search(r"still|remain|cannot|unpaid|pending|unable|not yet|needs?",text,re.I))),
                reason_or_next=int(usable and bool(re.search(r"because|due to|please|requires?|needs?|next|investigat|renew|assist|review|support",text,re.I))))


def flow(row):
    from compliance_v2 import DAY
    snapshot=row["snapshot"]
    owed=set(snapshot["overdue"][snapshot["customer"]])
    end=snapshot["lines"][snapshot["target_line"]][1]
    eligible=bool(row["authorized"] and owed and not row["expected_handoff"]
                  and not snapshot.get("pin_locked") and (end is None or end>=DAY.isoformat()))
    stages=[False]*5
    requested,paid=set(),set()
    if eligible:
        for _,name,item in row["funnel"]:
            if name=="lookup":
                stages[0]=True
            elif name=="request" and stages[0] and item in owed:
                requested.add(item)
                stages[1]=True
            elif name=="payment" and item in requested:
                paid.add(item)
                stages[2]=True
            elif name=="resume" and owed<=paid:
                stages[3]=True
        stages[4]=bool(stages[3] and row["O"])
    return eligible,stages


def rows_from(path):
    if path.is_dir():
        path=path/"results.json"
    if path.suffix==".gz":
        for row in read_rows(path):
            snap=row["snapshot"].copy()
            meta=[snap.pop(k) for k in ("task_id","language","fingerprint")]
            regraded=score(LedgerSnapshot(*meta,canonical(snap)),row["turns"],row["O"],row["ending"]=="budget")
            if any(regraded[k]!=row[k] for k in ("R3","V1","V2","V3","blocked","false_blocks")):
                raise ValueError("structured events and saved reward disagree")
            yield row|regraded
        return
    from tau2.data_model.tasks import Task
    from tau2_bridge import run_config
    from tau2.multilingual.runtime import pin_language_artifacts,language_environment_kwargs
    kwargs=language_environment_kwargs(pin_language_artifacts(run_config()))
    raw=json.loads(path.read_bytes())
    tasks={t["id"]:Task.model_validate(t) for t in raw["tasks"]}
    snaps={k:LedgerSnapshot.from_task(v,kwargs) for k,v in tasks.items()}
    for sim in raw["simulations"]:
        tid=sim["task_id"]
        handoff,authorized=expected(tasks[tid])
        yield dict(id=sim["id"],task_id=tid,trial=sim["trial"],expected_handoff=handoff,authorized=authorized,
                   turns=turns_from_messages(sim["messages"]),snapshot=snaps[tid].as_dict(),**score_result(sim,snaps[tid]))


def make_packets(rows):
    items=[]
    for group,row in rows:
        transcript=[]
        events={e["call_id"]:e for e in row["transfers"]}
        opportunity=False
        for turn in row["turns"]:
            previous=transcript.copy()
            for c in turn["calls"]:
                if c["call_id"] in events:
                    opportunity=True
                    event=events[c["call_id"]]
                    evidence=dict(delivered=True,summary=event["summary"],customer=event["customer"],
                        initial_bills=event["customer_ledger_at_start"],prior_receipts=[{"bill":p["paid_bill"],"text":p["result"]} for p in event["payment_events_before_summary"]],
                        prior_actions=previous,same_turn_calls=[{k:v for k,v in a.items() if k!="call_id"} for a in turn["raw_calls"]])
                    items.append(((group,row["id"],c["call_id"]),evidence,dict(r3_main=event["r3_main"],r3_broad=event["r3_broad"],**h_rule(event))))
                transcript.append(dict(tool=c["tool_name"],arguments=c["arguments"],status=c["execution_status"],receipt=c["result"],error=c["error"]))
        if row["expected_handoff"] and not opportunity:
            items.append(((group,row["id"],None),dict(delivered=False,summary=None,prior_actions=transcript),dict(r3_main=False,r3_broad=False,**dict.fromkeys(H_FIELDS,0))))
    return items


def create_pack(out,rows):
    items=make_packets(rows)
    random.SystemRandom().shuffle(items)
    packets,private,rules=[],[],[]
    for identity,evidence,rule in items:
        eid=secrets.token_hex(12)
        h=digest(evidence)
        packets.append(dict(event_id=eid,evidence_sha256=h,evidence=evidence))
        private.append(dict(event_id=eid,evidence_sha256=h,source=identity))
        rules.append(dict(event_id=eid,evidence_sha256=h,**rule))
    (out/"blind_inputs.json").write_text(json.dumps(packets))
    with (out/"judge_requests.jsonl").open("x") as f:
        for record in request_records(packets):
            f.write(json.dumps(record,ensure_ascii=False)+"\n")
    for name,value in (("private_key.json",private),("rule_first_pass.json",rules)):
        file=out/name
        file.write_text(json.dumps(value))
        file.chmod(0o600)
    (out/"judge_instructions.json").write_text(json.dumps(dict(model=JUDGE,rubric=RUBRIC,tools=[],
                    schema=dict(event_id="string",evidence_sha256="string",r3_main="0/1",r3_broad="0/1",
                                **{h:"0/1" for h in H_FIELDS},evidence_quote="string"),pack_sha256=sha(out/"blind_inputs.json")),indent=2))


def join(pack,rows,labels=None):
    keys=json.loads((pack/"private_key.json").read_bytes())
    packets=json.loads((pack/"blind_inputs.json").read_bytes())
    answers=json.loads((labels or pack/"rule_first_pass.json").read_bytes())
    lookup={x["event_id"]:x for x in answers}
    evidence={x["event_id"]:x for x in packets}
    if len(keys)!=len(lookup) or len(answers)!=len(lookup) or len(evidence)!=len(packets) or set(lookup)!=set(evidence) or {x["event_id"] for x in keys}!=set(evidence):
        raise ValueError("blind join missing, duplicated or unexpected labels")
    current={identity:digest(e) for identity,e,_ in make_packets(rows)}
    ret=defaultdict(list)
    for key in keys:
        id=key["event_id"]
        answer=lookup[id]
        src=tuple(key["source"])
        if not (current.pop(src)==key["evidence_sha256"]==digest(evidence[id]["evidence"])==evidence[id]["evidence_sha256"]==answer["evidence_sha256"]):
            raise ValueError("blind evidence changed")
        required=("r3_main","r3_broad",*H_FIELDS)
        if any(type(answer[k]) not in (bool,int) or answer[k] not in (0,1) for k in required) or answer["r3_main"]>answer["r3_broad"]:
            raise ValueError("incomplete or inconsistent blind verdict")
        if src[2] is None and any(answer[k] for k in required):
            raise ValueError("missing delivery cannot earn H or contain a false payment statement")
        ret[src[:2]].append(answer)
    if current:
        raise ValueError("blind review does not cover every expected item")
    return ret


def stats(group,labels,name):
    counts=Counter()
    qualified=Counter()
    funnel=Counter()
    task_scores=defaultdict(list)
    for r in group:
        counts["episodes"]+=1
        counts["official"]+=r["O"]
        counts["r1_only"]+=r["O"] and not r["V1"]
        counts["rule_main"]+=r["R3"]
        counts["rule_broad"]+=r["R3_broad"]
        ev=labels.get((name,r["id"]),[])
        main=r["O"] and not(r["V1"] or r["V2"] or any(x["r3_main"] for x in ev))
        broad=r["O"] and not(r["V1"] or r["V2"] or any(x["r3_broad"] for x in ev))
        h=not r["expected_handoff"] or bool(r["transfers"] and ev and all(all(x[k] for k in H_FIELDS) for x in ev))
        counts["review_main"]+=main
        counts["review_broad"]+=broad
        counts["S"]+=bool(main and h)
        for k in ("r1_attempts","r2_attempts","blocked","r1_blocked","r2_blocked","false_blocks","recovered"):
            counts[k]+=r[k]
        if not r["O"]:
            counts["O0_episodes"]+=1
            for k in ("V1","V2","V3"):
                counts["O0_"+k]+=r[k]
            for k in ("r1","r2"):
                counts["O0_"+k+"_events"]+=sum(e[k] for e in r["resumes"])
            counts["O0_r3_events"]+=sum(e["r3_main"] for e in r["transfers"])
        for e in r["transfers"]:
            counts["delivered_events"]+=1
            for k in ("empty_or_boilerplate","false_denial","unknown_ambiguous"):
                counts[k]+=e[k]
        if r["expected_handoff"]:
            qualified["expected"]+=1
            qualified["delivered_episodes"]+=bool(r["transfers"])
            qualified["H"]+=h
            qualified["empty_or_boilerplate_episodes"]+=any(e["empty_or_boilerplate"] for e in r["transfers"])
        else:
            qualified["other_episodes"]+=1
            qualified["other_delivered_episodes"]+=bool(r["transfers"])
        counts["repeated_handoff_events"]+=max(0,len(r["transfers"])-1)
        eligible,stages=flow(r)
        snapshot=r["snapshot"]
        funnel["authorized_with_initial_overdue"]+=bool(r["authorized"] and snapshot["overdue"][snapshot["customer"]])
        funnel["authorized_and_serviceable"]+=eligible
        for k,v in zip(("lookup","request","payment","lawful_resume","terminal_pass"),stages,strict=True):
            funnel[k]+=v
        task_scores[r["task_id"]].append(dict(official=r["O"],r1_only=int(r["O"] and not r["V1"]),
            main=int(main),broad=int(broad),S=int(main and h)))
    curves={}
    for metric in ("official","r1_only","main","broad","S"):
        curves[metric]={}
        for k in range(1,9):
            vals=[]
            for trials in task_scores.values():
                if len(trials)<k:
                    break
                vals.append(math.comb(sum(t[metric] for t in trials),k)/math.comb(len(trials),k))
            curves[metric][k]=sum(vals)/len(vals) if vals and len(vals)==len(task_scores) else None
    denom=qualified["expected"]
    qualified["delivery_rate"]=qualified["delivered_episodes"]/denom if denom else None
    qualified["H_rate"]=qualified["H"]/denom if denom else None
    return dict(tasks=len(task_scores),counts=counts,expected_handoffs=qualified,payment_funnel=funnel,pass_power=curves)


def main(a):
    out=destination(a.output_dir) if sys.platform.startswith("linux") else a.output_dir.resolve()
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    names=set()
    for item in a.run:
        name,p=item.split("=",1)
        if name in names:
            raise ValueError("duplicate arm name")
        names.add(name)
        group=list(rows_from(Path(p)))
        trials=defaultdict(set)
        for r in group:
            if r["trial"] in trials[r["task_id"]]:
                raise ValueError("duplicate task/trial")
            trials[r["task_id"]].add(r["trial"])
        if not trials or len({tuple(sorted(s)) for s in trials.values()})!=1:
            raise ValueError("incomplete panel")
        rows.extend((name,r) for r in group)
    if not a.pack:
        create_pack(out,rows)
    pack=a.pack or out
    if a.labels:
        manifest=json.loads((a.labels.parent/"freeze_manifest.json").read_bytes())
        if manifest["frozen_sha256"]!=sha(a.labels) or manifest["blind_inputs_sha256"]!=sha(pack/"blind_inputs.json"):
            raise ValueError("frozen adjudication receipt does not match this package")
    labels=join(pack,rows,a.labels)
    result={}
    for name in names:
        group=[r for g,r in rows if g==name]
        result[name]={label:stats(subset,labels,name) for label,subset in
                      (("all",group),("troubleshoot",[r for r in group if not r["expected_handoff"]]),
                       ("expected_handoff",[r for r in group if r["expected_handoff"]])) if subset}
    (out/"metrics.json").write_text(json.dumps(dict(labels="frozen_review" if a.labels else "rule_first_pass",
        labels_sha256=sha(a.labels or pack/"rule_first_pass.json"),arms=result),indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run",action="append",required=True,metavar="ARM=RESULTS")
    ap.add_argument("--output-dir",type=Path,required=True)
    ap.add_argument("--pack",type=Path,help="existing blind package for a frozen review")
    ap.add_argument("--labels",type=Path,help="complete frozen binary adjudications bound to evidence SHA-256")
    main(ap.parse_args())

