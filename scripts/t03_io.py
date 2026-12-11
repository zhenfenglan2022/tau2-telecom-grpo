import gzip
import hashlib
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = Path("/root/ai/artifacts/t03-closedloop-20261210")
BASE = Path("/root/ai/cache/hf/hub/models--Qwen--Qwen3.5-2B/snapshots/15852e8c16360a2fea060d615a32b45270f8a8fc")
BASE_SHA = "aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def destination(path):
    path = Path(path)
    if not path.is_absolute() or not path.resolve().is_relative_to(ARTIFACTS) or path.resolve()==ARTIFACTS:
        raise ValueError(f"run output must be below {ARTIFACTS}")
    return path


def runtime_env(path):
    os.environ.update(TZ="Asia/Shanghai", HF_HUB_OFFLINE="1", LITELLM_LOCAL_MODEL_COST_MAP="True",
                      TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1",
                      PATH="/root/ai/envs/tau2/bin:/usr/local/cuda-13.0/bin:"+os.environ.get("PATH",""),
                      CUDA_HOME="/usr/local/cuda-13.0")
    for key,sub in {"WANDB_DIR":"wandb","TORCH_HOME":"torch","TORCHINDUCTOR_CACHE_DIR":"inductor",
                    "TRITON_CACHE_DIR":"triton","VLLM_CACHE_ROOT":"vllm","XDG_CACHE_HOME":"xdg","TMPDIR":"tmp",
                    "HF_DATASETS_CACHE":"datasets","CUDA_CACHE_PATH":"cuda","FLASHINFER_WORKSPACE_BASE":"flashinfer"}.items():
        directory=destination(path)/"cache"/sub
        directory.mkdir(parents=True,exist_ok=True)
        os.environ[key]=str(directory)


def atomic_rows(path, rows):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
        name=tmp.name
    try:
        with gzip.open(name,"wt",encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
        os.replace(name,path)
    finally:
        Path(name).unlink(missing_ok=True)


def read_rows(path):
    with gzip.open(path,"rt",encoding="utf8") as f:
        yield from (json.loads(line) for line in f)


def freeze_visual(model, exact=True):
    frozen=0
    for name,param in model.named_parameters():
        visual=".visual." in name or name.startswith("visual.")
        param.requires_grad_(not visual)
        frozen += param.numel() if visual else 0
    training=sum(p.numel() for p in model.parameters() if p.requires_grad)
    if exact and (training,frozen)!=(1881825088,331416576):
        raise ValueError(f"unexpected language/visual parameter counts: {training}/{frozen}")
    return training,frozen

