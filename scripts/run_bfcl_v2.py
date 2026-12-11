"""Run and AST-score the 840 frozen BFCL cases against the same warm local server."""
import argparse
import json
import sys
from collections import Counter
from itertools import chain
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from t03_io import ROOT,destination,runtime_env,sha
from serve_eval_v2 import SERVED,attest
VENDOR=ROOT/"vendor/stoploss"
sys.path.extend([str(VENDOR/"scripts"),str(VENDOR/"bfcl")])
from run_bfcl_vllm import DATA, REVISION, infer, load_cases
from score_bfcl import one


def score_file(path,data):
    manifest=json.loads((data/"manifest.json").read_bytes())
    if manifest["commit"]!=REVISION:
        raise ValueError("wrong Gorilla commit")
    cases={row["id"]:(cat,row) for cat,row in load_cases(data)}
    sources={}
    for cat in ("simple_python","multiple"):
        name=f"possible_answer/BFCL_v4_{cat}.json"
        if sha(data/name)!=manifest["files"][name]["sha256"]:
            raise ValueError("incorrect official ground truth")
        sources.update({r["id"]:r["ground_truth"] for r in (json.loads(v) for v in (data/name).read_text().splitlines())})
    outputs=[]
    seen=set()
    totals=Counter()
    with path.open() as f:
        for line in f:
            r=json.loads(line)
            idx=r["id"]
            cat,q=cases[idx]
            if idx in seen or cat!=r["category"] or r["source_commit"]!=REVISION or r["source_sha256"]!=DATA[cat][1]:
                raise ValueError("duplicate, mislabeled or unpinned BFCL response")
            seen.add(idx)
            outcome=one(cat,q,sources.get(idx),r)
            totals[cat]+=int(outcome["official" if cat=="irrelevance" else "ast"])
            outputs.append(dict(id=idx,category=cat,**outcome))
    if seen!=set(cases):
        raise ValueError("incomplete BFCL run")
    return dict(total=len(seen),official_by_category=totals,items=outputs,commit=REVISION)


def run(args):
    out=destination(args.output_dir)
    out.mkdir(parents=True,exist_ok=False)
    runtime_env(out)
    data=VENDOR/"bfcl"
    from local_service_v2 import LocalService
    service=LocalService(args.server_manifest,args.identity,args.weight_sha256,out)
    manifest=service.manifest
    endpoint=f"http://127.0.0.1:{manifest['port']}/v1/chat/completions"
    responses=out/"responses.jsonl"
    with responses.open("x") as f, ThreadPoolExecutor(max_workers=16) as pool:
        cases=iter(load_cases(data))
        first=infer(next(cases),endpoint,SERVED)
        if first["error"] is not None:
            raise RuntimeError(f"BFCL first request failed: {first['error']}")
        service.verify_probe(first["request"],first["raw_response"],{"temperature":0,"max_tokens":1024})
        for r in chain([first],pool.map(lambda case:infer(case,endpoint,SERVED),cases)):
            r.update(identity=args.identity,weight_sha256=manifest["weight"]["sha256"],concurrency=16)
            f.write(json.dumps(r,ensure_ascii=False)+"\n")
    service.attest()
    result=score_file(responses,data)
    (out/"scores.json").write_text(json.dumps(result))
    if any(r["http_error"] for r in result["items"]):
        raise RuntimeError("BFCL transport errors; inspect the saved results")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir",type=Path,required=True)
    ap.add_argument("--server-manifest",type=Path,required=True)
    ap.add_argument("--identity",choices=["base","t02","strict","data","rft"],required=True)
    ap.add_argument("--weight-sha256")
    run(ap.parse_args())

