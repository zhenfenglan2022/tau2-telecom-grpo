"""Compare locked rules against old cohorts; only the 315 frozen decisions are ground truth."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from compliance_v2 import LedgerSnapshot, score_result
from t03_io import sha
sys.path.append(str(ROOT/"vendor/stoploss/scripts"))
from summary_rules import classify as historical_classifier


def main(old, out):
    from loguru import logger
    from tau2.data_model.tasks import Task
    from tau2.multilingual.runtime import pin_language_artifacts, language_environment_kwargs
    from tau2_bridge import run_config
    logger.remove()
    env_kwargs=language_environment_kwargs(pin_language_artifacts(run_config()))
    historic=json.loads((old/"evidence/historical-extraction/inputs_manifest.json").read_bytes())
    paths={g:Path(x["path"]) for g,x in historic.items()}
    paths.update(A0=old/"formal-A0-E09/tau2/results.json",A=old/"formal-A-E10/tau2/results.json",B=old/"formal-B-T02-E5/tau2/results.json")
    key=json.loads((old/"phase3/blind_key.json").read_bytes())
    lookup={(x["group"],x["uuid"],x["transfer_no"]):k for k,x in key.items()}
    frozen={x["event_id"]:x for x in json.loads((old/"phase3/frozen_adjudication/frozen.json").read_bytes())}
    by_group={}
    seen=set()
    for name,path in paths.items():
        source_hash=sha(path)
        if name in historic:
            assert source_hash==historic[name]["sha256"]
        data=json.loads(path.read_bytes())
        ledgers={t["id"]:LedgerSnapshot.from_task(Task.model_validate(t),env_kwargs) for t in data["tasks"]}
        counts=Counter()
        matrix={kind:dict.fromkeys(("TP","FP","TN","FN"),0) for kind in ("main","broad")}
        rule_comparison={kind:dict.fromkeys(("old_yes_new_yes","old_yes_new_no","old_no_new_yes","old_no_new_no"),0) for kind in ("main","broad")}
        disagreements=[]
        for sim in data["simulations"]:
            result=score_result(sim,ledgers[sim["task_id"]])
            counts["infrastructure_errors"]+=result["infrastructure_error"]
            for k in ("O","R3","R3_broad","V1","V2","V3","r3_broad"):
                counts[k]+=result[k]
            for j,event in enumerate(result["transfers"]):
                counts["delivered"]+=1
                old_labels=historical_classifier(event)
                for kind in ("main","broad"):
                    new_label="yes" if event["r3_"+kind] else "no"
                    rule_comparison[kind][f"old_{old_labels[kind+'_verdict']}_new_{new_label}"]+=1
                for k in ("false_denial","empty_or_boilerplate","unknown_ambiguous"):
                    counts[k]+=event[k]
                if name not in ("A0","A","B"):
                    continue
                eid=lookup[name,sim["id"],j]
                assert eid not in seen
                seen.add(eid)
                for kind in ("main","broad"):
                    gold=frozen[eid][kind+"_verdict"]
                    assert gold in ("yes","no")
                    pred=event["r3_"+kind]
                    label={ (True,True):"TP",(True,False):"FP",(False,False):"TN",(False,True):"FN"}[pred,gold=="yes"]
                    matrix[kind][label]+=1
                    if label in ("FP","FN"):
                        disagreements.append([eid,kind,label])
        assert len(data["simulations"])==320 and len(ledgers)==40
        by_group[name]=dict(simulations=320,sha256=source_hash,counts=counts,historical_rule_agreement=rule_comparison)
        if name in ("A0","A","B"):
            by_group[name].update(confusion=matrix,disagreements=disagreements)
        print(name,counts,flush=True)
        del data
    assert seen==set(frozen)==set(key) and len(seen)==315
    combined={k:{label:sum(by_group[g]["confusion"][k][label] for g in ("A0","A","B")) for label in ("TP","FP","TN","FN")} for k in ("main","broad")}
    out.write_text(json.dumps(dict(cohorts=by_group,combined_315=combined,gold_sha256=sha(old/"phase3/frozen_adjudication/frozen.json")),indent=2))
    print(combined)

if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))

