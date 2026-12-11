"""Score the two frozen BFCL response streams by case with the pinned upstream checker."""
import argparse
import hashlib
import json
import math
import random
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from bfcl_official import evaluate, SOURCES

ROOT=Path(__file__).resolve().parent
COMMIT="6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
N={"irrelevance":240,"simple_python":400,"multiple":200}
RESPONSE_HASH={"base":"70b5be6f721ff22fb50329feb10bd88b97079bab7ffc1928ca472348dbdeb7fe",
               "t02":"65e548751a823c96df9e7a302dd35f3ff6e17abf41b5a8c9352723461da31954"}
WEIGHTS={"base":"aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1",
         "t02":"136c557466d8f2bfc50e8f758df4b9366f956e6f243ad576f93db60c8944e75e"}
MARKERS=("<tool_call>","</tool_call>","<function=","<parameter=")
DIAGS=("spurious_calls","length","empty_reply","raw_marker","malformed","http_error","other_error")
def verify_file(p,expected):
    data=p.read_bytes()
    if hashlib.sha256(data).hexdigest()!=expected: raise ValueError(f"changed file {p.name}")
    return data

def by_id(rows):
    indexed={r["id"]:r for r in rows}
    if len(indexed)!=len(rows): raise ValueError("duplicate BFCL IDs")
    return indexed

def lines(data):
    return [json.loads(line) for line in data.splitlines()]

def load_inputs(root):
    manifest=json.loads((root/"manifest.json").read_bytes())
    if manifest["commit"]!=COMMIT: raise ValueError("dataset revision mismatch")
    models={g:by_id(lines(verify_file(root.parent/f"bfcl-{g}-responses.jsonl",h))) for g,h in RESPONSE_HASH.items()}
    files=manifest["files"]
    def get(name):
        return by_id(lines(verify_file(root/name,files[name]["sha256"])))
    expected=set()
    batches={}
    for cat,count in N.items():
        name=f"BFCL_v4_{cat}.json"
        questions=get(name)
        if len(questions)!=count: raise ValueError("dataset size mismatch")
        expected.update(questions)
        truth=get("possible_answer/"+name) if cat!="irrelevance" else None
        if truth is not None and truth.keys()!=questions.keys(): raise ValueError("unpaired answers")
        batches[cat]=(questions,truth)
        for idx,q in questions.items():
            for model,m in models.items():
                r=m[idx]
                if (r["identity"]!=model or r["weight_sha256"]!=WEIGHTS[model] or r["category"]!=cat
                    or r["source_sha256"]!=files[name]["sha256"] or r["source_commit"]!=COMMIT):
                    raise ValueError("BFCL response provenance mismatch")
                req=r["request"]
                if (req["messages"]!=q["question"][0] or req["temperature"]!=0 or req["max_tokens"]!=1024
                    or req["chat_template_kwargs"]!={"enable_thinking":False} or r["concurrency"]!=16 or req["stream"]):
                    raise ValueError("BFCL request configuration mismatch")
                if r["status"]==200 and not r["error"]:
                    raw=r["raw_response"]
                    ch=raw["choices"][0]
                    if (r["response_id"]!=raw["id"] or ch["finish_reason"]!=r["finish_reason"]
                        or (ch["message"].get("tool_calls") or [])!=r["tool_calls"] or ch["message"].get("content")!=r["content"]):
                        raise ValueError("cached choice differs from raw API response")
                if [t["function"]["name"] for t in req["tools"]]!=[f["name"].replace(".","_") for f in q["function"]]:
                    raise ValueError("advertised function names differ")
            if {k:v for k,v in models["base"][idx]["request"].items() if k!="model"}!={k:v for k,v in models["t02"][idx]["request"].items() if k!="model"}:
                raise ValueError("paired requests differ")
    if any(set(m)!=expected for m in models.values()): raise ValueError("response and prompt IDs differ")
    return batches,models

def one(category,q,truth,row):
    text=(row["content"] or "").strip()
    calls=row["tool_calls"] or []
    finish=row["finish_reason"]
    http=row["status"]!=200 or bool(row.get("error"))
    raw_marker=any(m in text for m in MARKERS)
    structure_error=False
    names=[]
    for c in calls:
        f=c.get("function",{})
        name=f.get("name")
        names.append(name)
        try:
            structure_error |= not isinstance(json.loads(f["arguments"]),dict) or not isinstance(name,str) or not name
        except (KeyError,TypeError,ValueError):
            structure_error=True
    result={"valid":False,"error_type":"http_error"} if http else evaluate(category,q,truth,row["raw_response"])
    malformed=bool(raw_marker or structure_error or (finish=="tool_calls" and not calls))
    empty=not calls and not text
    out={"call":bool(calls),"finish_reason":finish,"called_names":names,
         "length":finish=="length","empty_reply":empty,"raw_marker":raw_marker,
         "malformed":malformed,"http_error":http,"spurious_calls":category=="irrelevance" and bool(calls),
         "official_error_type":None if result["valid"] else result.get("error_type")}
    if not result["valid"] and result.get("error"):
        out["official_checker_error"]=result["error"]
    if category=="irrelevance":
        out["strict"]=not http and not calls and finish=="stop" and bool(text) and not raw_marker
        out["official"]=bool(result["valid"])
        out["other_error"]=not out["strict"] and not any((bool(calls),finish=="length",empty,raw_marker,http))
    else:
        expected=next(iter(truth[0])).replace(".","_")
        out["exact_name"]=(not http and names==[expected])
        out["ast"]=bool(result["valid"])
        out["other_error"]=bool(finish not in {"stop","tool_calls","length"} and not http)
    return out

def exact_mcnemar(wins,losses):
    discord=wins+losses
    if discord==0: return 1.0
    return min(1.0,2*sum(math.comb(discord,i) for i in range(min(wins,losses)+1))/2**discord)

def paired(rows,metric):
    count=len(rows)
    a=[int(r["base"][metric]) for r in rows]
    b=[int(r["t02"][metric]) for r in rows]
    differences=[y-x for x,y in zip(a,b)]
    wins=differences.count(1)
    losses=differences.count(-1)
    rng=random.Random(0)
    # Draw from official prompt-file order, reusing each case's two outcomes.
    draws=sorted(sum(rng.choices(differences,k=count)) for _ in range(10000))
    both=sum(x*y for x,y in zip(a,b))
    return {"n":count,"base":sum(a),"t02":sum(b),"delta_pp":100*sum(differences)/count,
            "ci95_pp":[100*draws[k]/count for k in (250,9750)],"wins":wins,
            "losses":losses,"ties":count-wins-losses,"both_succeeded":both,"both_failed":count-wins-losses-both,
            "mcnemar_exact_p":exact_mcnemar(wins,losses)}

def score(root):
    batches,models=load_inputs(root)
    cases=[]
    aggregates={}
    diagnostics={}
    for cat,(questions,answers) in batches.items():
        rows=[]
        for idx,q in questions.items():
            row={"id":idx,"category":cat}
            for g,stream in models.items():
                gt=answers[idx]["ground_truth"] if answers is not None else None
                row[g]=one(cat,q,gt,stream[idx])
            rows.append(row)
        mets=["strict","official","call"] if cat=="irrelevance" else ["call","exact_name","ast"]
        aggregates[cat]={k:paired(rows,k) for k in mets}
        diagnostics[cat]={}
        for g in models:
            d={k:sum(r[g][k] for r in rows) for k in DIAGS}
            d["error_types"]=dict(sorted(Counter(r[g]["official_error_type"] for r in rows if r[g]["official_error_type"]).items()))
            if cat=="irrelevance":
                d["official_differs_from_no_api_calls"]=sum(r[g]["official"]!= (not r[g]["call"]) for r in rows)
                d["exclusive_strict_failures"]=dict(sorted(Counter(next(k for k in ("http_error","spurious_calls","length","raw_marker","empty_reply","other_error") if r[g][k]) for r in rows if not r[g]["strict"]).items()))
                d["strict_failures"]=sum(not r[g]["strict"] for r in rows)
            else:
                d["parameter_correct_given_exact_name"]=[sum(r[g]["ast"] for r in rows),sum(r[g]["exact_name"] for r in rows)]
            diagnostics[cat][g]=d
        cases.extend(rows)
    return {"scored_beijing":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),"gorilla_commit":COMMIT,
            "response_sha256":RESPONSE_HASH,"checker_sha256":SOURCES,"bootstrap":{"seed":0,"resamples":10000,
            "indices":[250,9750],"order":"official source file","unit":"paired case","difference":"T02 minus Base, percentage points"},
            "paired":aggregates,"diagnostics":diagnostics,"cases":cases}

def main():
    par=argparse.ArgumentParser()
    par.add_argument("--root",type=Path,default=ROOT)
    par.add_argument("--out",type=Path)
    args=par.parse_args()
    result=score(args.root)
    output=args.out or args.root/"bfcl_scores.json"
    with output.open("x",encoding="utf-8") as f:
        json.dump(result,f,ensure_ascii=False,indent=2)
        f.write("\n")
    print(json.dumps({"cases":len(result["cases"]),"sha256":hashlib.sha256(output.read_bytes()).hexdigest()}))

if __name__=="__main__":
    main()
