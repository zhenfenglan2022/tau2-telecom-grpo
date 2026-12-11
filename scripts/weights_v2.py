"""Fingerprint the exact safetensors set declared by a standard HF checkpoint."""
import hashlib
import json
import struct
from pathlib import Path
from t03_io import sha


def model_shapes(folder):
    shapes={}
    for path in sorted(Path(folder).glob("*.safetensors")):
        with path.open("rb") as f:
            n=struct.unpack("<Q",f.read(8))[0]
            if n>100_000_000:
                raise ValueError("invalid safetensors header")
            for k,v in json.loads(f.read(n)).items():
                if k=="__metadata__":
                    continue
                if k in shapes:
                    raise ValueError(f"duplicate tensor {k}")
                shapes[k]=v["shape"]
    return shapes


def validate_inference_shapes(actual,base):
    # HF does not serialize the standalone multi-token prediction head in a
    # normal fine-tune. vLLM 0.32.0 explicitly skips mtp.* for this target.
    omitted={k for k in base.keys()-actual.keys() if k.startswith("mtp.")}
    expected={k:v for k,v in base.items() if k not in omitted}
    if not actual or actual!=expected:
        raise ValueError("checkpoint is missing or has changed an inference tensor")
    return sorted(omitted)


def weights(folder):
    folder=Path(folder)
    index=folder/"model.safetensors.index.json"
    if index.is_file():
        names=sorted(set(json.loads(index.read_bytes())["weight_map"].values()))
    else:
        names=["model.safetensors"]
    if not names or any(Path(n).name!=n or not n.endswith(".safetensors") for n in names):
        raise ValueError("invalid safetensors shard manifest")
    if {p.name for p in folder.glob("*.safetensors")}!=set(names):
        raise ValueError("shard list differs from checkpoint index")
    hashes={n:sha(folder/n) for n in names}
    combined=next(iter(hashes.values())) if len(names)==1 else hashlib.sha256(json.dumps(hashes,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    return dict(sha256=combined,files=hashes,bytes=sum((folder/n).stat().st_size for n in names))

