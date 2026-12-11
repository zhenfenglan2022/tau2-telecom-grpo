"""Sample the fixed 80 × 8 interaction budget from an already loaded Base service."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from t03_io import BASE, BASE_SHA, ROOT, atomic_rows, destination, runtime_env, sha
from task_data_v2 import schedule, training_tasks

SAMPLING={"temperature":1.0,"top_p":1.0,"max_tokens":1024}
EFFECTIVE={**SAMPLING,"top_k":(0,-1),"presence_penalty":0,"frequency_penalty":0,"repetition_penalty":1}


def generate_one(service,context):
    from serve_eval_v2 import SERVED
    body=dict(model=SERVED,prompt=context,return_token_ids=True,logprobs=0,stop_token_ids=[248044,248046],**SAMPLING)
    raw=service.post("completions",body,EFFECTIVE)
    choice=raw["choices"][0]
    ids=choice["token_ids"]
    probs=choice["logprobs"]["token_logprobs"]
    if len(ids)!=len(probs) or len(ids)!=raw["usage"]["completion_tokens"] or raw["usage"]["prompt_tokens"]!=len(context):
        raise ValueError("vLLM did not preserve input or generated token boundaries")
    return ids,probs


def sample(args):
    out=destination(args.output_dir)
    out.mkdir(parents=True,exist_ok=False)
    runtime_env(out)
    from transformers import AutoTokenizer
    from episode_v2 import task_kit
    from local_service_v2 import LocalService
    from rollout_v2 import collect
    service=LocalService(args.server_manifest,"base",BASE_SHA,out)
    source=ROOT/"data/t02_schedule.json"
    groups=schedule(source)
    tasks=training_tasks(groups)
    kits={i:task_kit(t) for i,t in tasks.items()}
    tok=AutoTokenizer.from_pretrained(service.manifest["model_path"],local_files_only=True)
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        def generate(contexts):
            return list(pool.map(lambda ctx:generate_one(service,ctx),contexts))
        for step,group in enumerate(groups,1):
            rows=collect([kits[t] for t in group for _ in range(8)],tok,generate,stop_ids=(248044,248046))
            for i,r in enumerate(rows):
                r.update(step=step,index=i,trial=i%8,source_weight_sha256=BASE_SHA,schedule_sha256=sha(source))
            atomic_rows(out/f"step-{step:04d}-structured.jsonl.gz",rows)
    service.attest()


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir",type=Path,required=True)
    ap.add_argument("--server-manifest",type=Path,required=True)
    ap.add_argument("--concurrency",type=int,default=32)
    sample(ap.parse_args())

