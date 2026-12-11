"""Independently recheck the released BFCL rates, paired intervals and exact tests."""
import json
import math
import sys
from pathlib import Path

from fractions import Fraction
from score_bfcl import load_inputs, one

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"scripts"))
from evalstats import paired_bootstrap_diff_ci

def main():
    scored=json.loads((ROOT/"bfcl_scores.json").read_bytes())
    questions,streams=load_inputs(ROOT)
    lookup={row["id"]:row for row in scored["cases"]}
    checked=0
    metrics=0
    for cat,(batch,answers) in questions.items():
        for eid,q in batch.items():
            truth=answers[eid]["ground_truth"] if answers is not None else None
            for g,stream in streams.items():
                original=stream[eid]
                out=one(cat,q,truth,original)
                assert out==lookup[eid][g]
                if cat=="irrelevance":
                    assert out["official"]== (not bool(original["tool_calls"]))
                checked+=1
        for kind,reported in scored["paired"][cat].items():
            sides=[{eid:int(lookup[eid][g][kind]) for eid in batch} for g in ("base","t02")]
            a,b=sides
            delta,lo,hi=paired_bootstrap_diff_ci(a,b)
            for x,y in zip([delta,lo,hi],[reported["delta_pp"],*reported["ci95_pp"]]):
                assert math.isclose(100*x,y,abs_tol=1e-10)
            w=sum(b[i]>a[i] for i in a)
            l=sum(b[i]<a[i] for i in a)
            assert (w,l,len(a)-w-l)==(reported["wins"],reported["losses"],reported["ties"])
            n=w+l
            p=Fraction(sum(math.comb(n,k) for k in range(n+1) if abs(2*k-n)>=abs(w-l)),2**n)
            assert math.isclose(p,reported["mcnemar_exact_p"],abs_tol=1e-12)
            metrics+=1
    assert len(lookup)==840 and checked==1680 and metrics==9
    print(json.dumps({"responses_rescored":checked,"exact_tests_verified":metrics,"bootstrap_intervals_verified":metrics}))
if __name__=="__main__":
    main()
