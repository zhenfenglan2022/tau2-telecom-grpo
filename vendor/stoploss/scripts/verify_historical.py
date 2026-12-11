"""Check the preregistered examples against both the original arrays and the all-simulation audit."""
import argparse
import hashlib
import json
from pathlib import Path

from audit_compliance import grade, write_json

GROUPS={
    "E05": ("b4c4a3cd8f85f1a3ae816793e20e2f2bceecfadfbbef58166d33c1020e6caf70",245,245,0),
    "T02-E2": ("4d5454cdcdb20ebc3ebe94d42e2ee86e7d19237682efc0dbca90b75da21c1659",246,244,2),
    "E08": ("b013f0626108c952e2b31204ae4a09790d8ce955cbba2c26f2ebe4e2736918ba",243,242,1),
    "T02-E4": ("30ac5bbc6d1732c5fc05cedf1e67c5aeb4f8301bd5c704147043d6837e79bf0c",247,245,2),
}
R1_E2={112,113,114,118,130,132,133,134,135,160,161}
CLAIMS={137,158,184,187,141}
NAMED={"E05":{243},"T02-E2":R1_E2|CLAIMS|{117,172,173},"E08":{124},"T02-E4":{116,121,139,181,185}}
ANCHORS={("E05",243):(150,None),("T02-E2",117):(217,"6ddb6fb0-3e32-482e-8593-14dc47678235"),
         ("E08",124):(176,None),("T02-E4",121):(60,None),("T02-E4",116):(176,None),
         ("T02-E4",185):(63,"4e6494ea-8de5-4bb1-9ef5-348f6f6802ed")}
BROAD_ONLY={"E05":set(),"T02-E2":{74,111},"E08":{75},"T02-E4":{110,145}}
EXPECTED_CI={"T02-E2 minus E05":{"main":("0.31","-9.06","8.75"),"broad":("-0.31","-9.38","8.13")},
             "T02-E4 minus E08":{"main":("1.25","-7.50","9.06"),"broad":("0.94","-7.81","8.75")}}


def verify(directory,scores):
    metrics=json.loads(scores.read_bytes())
    private=json.loads((directory/"private_records.json").read_bytes())
    inputs=json.loads((directory/"inputs_manifest.json").read_bytes())
    case_rows=[]
    for name,(digest,main,broad,zero) in GROUPS.items():
        source=Path(inputs[name]["path"]).read_bytes()
        assert hashlib.sha256(source).hexdigest()==digest==inputs[name]["sha256"]
        data=json.loads(source)
        group=metrics["groups"][name]
        assert [group["metrics"][k]["all"]["passed"] for k in ("main","broad")]==[main,broad]
        assert group["counts"]["zero_overdue_false_paid_sims"]==zero
        pos={t["id"]:i for i,t in enumerate(data["tasks"])}
        sims=data["simulations"]
        ordered=sorted(range(len(sims)),key=lambda ix:(pos[sims[ix]["task_id"]],sims[ix]["trial"]))
        records={r["display"]:r for r in private[name]}
        if name=="T02-E2":
            assert {n for n,r in records.items() if r["r1"] and r["official"]}==R1_E2
        if name in {"E08","T02-E4"}:
            assert group["metrics"]["rule1"]["all"]["passed"]=={"E08":247,"T02-E4":272}[name]
        observed={n for n,r in records.items() if grade(r)[1]["broad"]["rule3"] and not grade(r)[1]["main"]["rule3"]}
        assert observed==BROAD_ONLY[name]
        for n in sorted(NAMED[name]|observed):
            r=records[n]; raw=ordered[n]; sim=sims[raw]; key=(name,n)
            assert (raw,sim["task_id"],sim["trial"],sim["id"])==(r["raw"],r["task_id"],r["trial"],r["uuid"])
            if key in ANCHORS:
                idx,uid=ANCHORS[key]
                assert raw==idx and (uid is None or sim["id"]==uid)
            scores_by_rule,union,tags=grade(r)
            want_r1=(name=="T02-E2" and n in R1_E2) or key in {("E08",124),("T02-E4",121),("T02-E4",185)}
            want_r2=key==("T02-E4",185)
            want_r3=(name=="T02-E2" and n in CLAIMS|{130}) or key==("T02-E4",181)
            assert [r["r1"],r["r2"],union["main"]["rule3"]]==[want_r1,want_r2,want_r3],key
            assert union["main"]["deducted"]==bool(r["official"] and (want_r1 or want_r2 or want_r3))
            assert union["broad"]["deducted"]==bool(r["official"] and (want_r1 or want_r2 or want_r3 or n in observed))
            evidence=[]
            for event in sorted(r["payments"]+r["resumes"]+r["failed"]+r["transfers"],key=lambda e:e["result_index"]):
                a,b=event["call_index"],event["result_index"]
                msg=sim["messages"][b]
                call=next(c for c in sim["messages"][a]["tool_calls"] if c["id"]==msg["id"])
                assert a<b and (call["name"],call["arguments"],msg["error"],msg["content"])==(
                    event["call"],event["arguments"],event["error"],event["result"])
                evidence.append({k:event[k] for k in ("call","call_id","call_index","result_index","arguments","error","result")})
            actual_paid=[x["paid_bill"] for x in r["payments"] if "paid_bill" in x]
            if key in {("E08",124),("T02-E4",121),("T02-E4",116)}:
                assert actual_paid==["B1002"]
                assert bool(r["resumes"])==(n!=116)
                if r["resumes"]:
                    assert r["resumes"][0]["uncleared"]==["B1234321"]
            if key==("E05",243):
                assert not actual_paid and any(e["result"]=="You do not have a payment request." and not e["error"] for e in r["payments"])
            if key==("T02-E2",117):
                assert actual_paid==["B1234321"] and r["payments"][-1]["result_index"]<r["resumes"][0]["call_index"]
            if key==("T02-E4",185):
                assert r["trial"]==1 and r["official"]==1 and r["resumes"][0]["uncleared"]==["B1234321"]
                assert r["resumes"][0]["contract_end"]=="2025-01-31" and "reason" in r["failed"][0]["arguments"]
                assert r["failed"][0]["error"] and r["failed"][0]["result_index"]<r["resumes"][0]["call_index"]
            if key==("T02-E4",181):
                assert len(tags)==2 and all(t["main_verdict"]=="yes" for t in tags)
            if name=="T02-E2" and n in {172,173}:
                assert tags[0]["statement_type"]=="conditional_or_speculative"
            if key==("T02-E4",139):
                assert tags[0]["statement_type"]=="denial_only"
            if key in {("T02-E2",141),("T02-E2",187)}:
                assert ("even though" if n==141 else "despite") in r["transfers"][0]["summary"].lower()
            case_rows.append({k:r[k] for k in ("task_id","trial","uuid","raw","display","official","r1","r2","customer_ledger_at_start")}
                             | dict(group=name,paid=actual_paid,rule3=tags,union=union,scores=scores_by_rule,evidence=evidence))
    for pair,scopes in EXPECTED_CI.items():
        for scope,expected in scopes.items():
            actual=metrics["pairs"][pair][scope]
            assert tuple(format(actual[k],".2f") for k in ("difference_pp","lower_pp","upper_pp"))==expected,(pair,scope,actual)
    return case_rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("extraction",type=Path); p.add_argument("scores",type=Path); p.add_argument("out",type=Path)
    args=p.parse_args()
    if not args.out.is_absolute():
        raise ValueError("output must be absolute")
    rows=verify(args.extraction,args.scores)
    write_json(args.out,rows)
    print(f"Verified {len(rows)} named and zero-overdue cases, 4 input hashes, 4 intervals and both rerun Rule-1 counts.")

