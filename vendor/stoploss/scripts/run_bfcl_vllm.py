"""Send the three pinned, single-turn BFCL datasets to local vLLM using only the standard library."""
import argparse
import copy
import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

REVISION = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
DATA = {
    "irrelevance": (240,"2b6ed4c2e992cdcf5f1678a701851f944bef7550ee026ed1ddb89efed5be01a6"),
    "simple_python": (400,"82dd63ba502eb2520c6b5d1d9a5c4b590e03ff261565175561f6228a367d1991"),
    "multiple": (200,"aef168155ebd74b7ac2401198b201343bc7d16d7a3d7e0d4e6d8ee82c6969b2a"),
}
TYPES = {name: target for target, names in {
    "string":"string any Any char String", "integer":"integer byte short long Bigint",
    "number":"number float double", "boolean":"boolean bool", "array":"array list tuple ArrayList Array Queue Stack",
    "object":"dict object HashMap Hashtable"}.items() for name in names.split()}


def properties(schema):
    for prop in schema.values():
        old = prop.get("type")
        prop["type"] = TYPES.get(old,"string")
        if old=="float":
            prop["format"]="float"
            prop["description"] += " This is a float type value."
        if prop["type"] not in ("array","object"):
            continue
        if "properties" in prop:
            properties(prop["properties"])
        elif "items" in prop:
            items=prop["items"]
            items["type"]=TYPES[items["type"]]
            if items["type"]=="array" and "items" in items:
                nested=items["items"]
                nested["type"]=TYPES[nested["type"]]
            elif items["type"]=="object" and "properties" in items:
                properties(items["properties"])


def convert_tools(functions):
    tools=[]
    for fn in copy.deepcopy(functions):
        fn["name"]=fn["name"].replace(".","_")
        fn["parameters"]["type"]="object"
        properties(fn["parameters"]["properties"])
        tools.append({"type":"function","function":fn})
    return tools


def load_cases(directory):
    for category,(count,sha) in DATA.items():
        raw=(directory/f"BFCL_v4_{category}.json").read_bytes()
        if hashlib.sha256(raw).hexdigest()!=sha:
            raise ValueError(f"file hash mismatch for {category}")
        rows=[json.loads(l) for l in raw.splitlines()]
        if len(rows)!=count or {r["id"] for r in rows}!={f"{category}_{i}" for i in range(count)}:
            raise ValueError(f"ID or count mismatch for {category}")
        for row in rows:
            if set(row)!={"id","question","function"} or len(row["question"])!=1 or not row["question"][0] or not row["function"]:
                raise ValueError(f"unexpected BFCL question schema in {row['id']}")
            yield category,row


def request_body(row,model):
    return {"model":model,"messages":row["question"][0],"tools":convert_tools(row["function"]),
            "temperature":0,"max_tokens":1024,"chat_template_kwargs":{"enable_thinking":False},"stream":False}


def infer(case, endpoint, model):
    cat,row=case
    body=request_body(row,model)
    started=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="milliseconds")
    tic=time.monotonic()
    req=urllib.request.Request(endpoint,data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
    record={"id":row["id"],"category":cat,"source_commit":REVISION,"source_sha256":DATA[cat][1],
            "started":started,"model":model,"request":body,"original_function_names":[f["name"] for f in row["function"]],
            "finish_reason":None,"content":None,"tool_calls":None,"raw_response":None,"status":None,"error":None}
    try:
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req,timeout=180) as resp:
            record["status"]=resp.status
            raw=resp.read()
            try:
                parsed=json.loads(raw)
            except ValueError:
                record["raw_response"]=raw.decode(errors="replace")
                raise
            record["raw_response"]=parsed
            c=parsed["choices"][0]
            record.update(response_id=parsed["id"],finish_reason=c["finish_reason"],content=c["message"].get("content"),
                          tool_calls=c["message"].get("tool_calls") or [])
    except urllib.error.HTTPError as exc:
        record.update(status=exc.code,error=str(exc.reason),raw_response=exc.read().decode(errors="replace"))
    except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
        record["error"]=f"{type(exc).__name__}: {exc}"
    record["duration_seconds"]=round(time.monotonic()-tic,3)
    return record


def run(data,out,endpoint,model,concurrency,server_manifest,identity):
    from serve_stoploss import SERVED, attest, sha
    url=urllib.parse.urlsplit(endpoint)
    if (url.scheme!="http" or url.hostname not in {"127.0.0.1","localhost","::1"} or url.username or url.password
            or url.path!="/v1/chat/completions" or url.query or url.fragment):
        raise ValueError("endpoint must be a local chat-completions URL")
    if not out.is_absolute() or concurrency<1:
        raise ValueError("use a fresh absolute output filename and positive concurrency")
    server=json.loads(server_manifest.read_bytes())
    if model != SERVED:
        raise ValueError("model alias differs from the attested launcher")
    attest(server,identity,url.port or 80)
    provenance={"identity":identity,"weight_sha256":server["weight"]["sha256"],"model_path":server["model_path"],
                "server_manifest_sha256":sha(server_manifest),"endpoint":endpoint,"concurrency":concurrency}
    cases=list(load_cases(data))
    errors=0
    with out.open("x",encoding="utf-8",buffering=1) as dest, ThreadPoolExecutor(max_workers=concurrency) as pool:
        for item in pool.map(lambda case:infer(case,endpoint,model),cases):
            item.update(provenance)
            dest.write(json.dumps(item,ensure_ascii=False)+"\n")
            errors+=item["error"] is not None
    attest(server,identity,url.port or 80)
    print(f"{len(cases)} requests, {errors} errors; {out}")
    return int(bool(errors))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--endpoint",default="http://127.0.0.1:8000/v1/chat/completions")
    parser.add_argument("--model",default="qwen3.5-2b")
    parser.add_argument("--concurrency",type=int,default=16)
    parser.add_argument("--server-manifest",type=Path,required=True)
    parser.add_argument("--identity",choices=["base","t02"],required=True)
    a=parser.parse_args()
    raise SystemExit(run(a.data,a.out,a.endpoint,a.model,a.concurrency,a.server_manifest,a.identity))

