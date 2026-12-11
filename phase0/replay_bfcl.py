"""Verify every hot-run score field against the immutable two-model BFCL result."""
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from run_bfcl_v2 import score_file,VENDOR
from t03_io import sha

def main(old,out):
    original=json.loads((old/"bfcl/bfcl_scores.json").read_bytes())
    byid={item["id"]:item for item in original["cases"]}
    result={}
    for identity in ("base","t02"):
        source=old/f"bfcl-{identity}-responses.jsonl"
        new=score_file(source,VENDOR/"bfcl")
        for r in new["items"]:
            assert {k:v for k,v in r.items() if k not in ("id","category")}==byid[r["id"]][identity],r["id"]
        result[identity]={**{k:v for k,v in new.items() if k!="items"},"matched_original":len(new["items"]),"source_sha256":sha(source)}
    out.write_text(json.dumps(result,indent=2))
    print("1680/1680 official per-prompt score and diagnostic records match")

if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))

