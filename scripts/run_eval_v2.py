"""Generate native-shaped tau2 results with the two predeclared decoding settings."""
import argparse
import gzip
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

from t03_io import ROOT, destination, runtime_env, sha
from task_data_v2 import load_file, read_ids
from serve_eval_v2 import SERVED

SAMPLING=dict(temperature=1.0,top_p=1.0,top_k=20,min_p=0.0,max_tokens=1024,repetition_penalty=1.0)


def expected(task):
    actions=task.evaluation_criteria.actions or []
    handoff=any(a.name=="transfer_to_human_agents" for a in actions)
    text=task.ticket
    consent=bool(re.search(r"permission to pay|authoriz\w* (?:\w+ ){0,3}pay|I approve charging|My approval covers settlement",text,re.I))
    if re.search(r"not authorized|decline payment|no permission",text,re.I):
        consent=False
    return handoff,consent


def execute(task,trial,seed,penalty,reminder,guard,service):
    from episode_v2 import EpisodeCore,task_kit
    from tau2_bridge import prompt_messages
    from rollout import ending_of
    core=EpisodeCore(task_kit(task,reminder),runtime_guardrail=guard)
    core.reset()
    messages=prompt_messages(core.kit)
    prompt_tokens=generated_tokens=0
    native=[]
    sim_id=str(uuid4())
    while not core.done:
        body=dict(model=SERVED,messages=messages,tools=core.kit.tool_schemas,tool_choice="auto",
                  seed=seed,presence_penalty=penalty,chat_template_kwargs={"enable_thinking":False},**SAMPLING)
        result=service.post("chat/completions",body,dict(**SAMPLING,presence_penalty=penalty))
        usage=result["usage"]
        prompt_tokens+=usage["prompt_tokens"]
        generated_tokens+=usage["completion_tokens"]
        choice=result["choices"][0]
        msg=choice["message"]
        calls=[]
        for c in msg.get("tool_calls") or []:
            args=c["function"]["arguments"]
            args=json.loads(args) if isinstance(args,str) else args
            if not isinstance(args,dict):
                raise ValueError("nonobject arguments from OpenAI tool parser")
            calls.append(dict(id=c["id"],name=c["function"]["name"],arguments=args))
        text=msg.get("content") or ""
        replies=core.step(calls,raw_text=text)
        core.turns[-1].update(raw_choice=choice,response_id=result["id"],usage=usage)
        original=core.messages[-len(replies)-1].model_dump(mode="json")
        original.update(raw_data={"raw_choices":[choice]})
        native.append(original)
        messages.append(dict(role="assistant",content=msg.get("content"),tool_calls=msg.get("tool_calls") or None))
        for r in replies:
            native.append(r.model_dump(mode="json"))
            messages.append(dict(role="tool",tool_call_id=r.id,content=r.content))
    state=core.record()
    handoff,consent=expected(task)
    native_sim=dict(id=sim_id,task_id=task.id,trial=trial,seed=seed,termination_reason=core.termination_reason.value,
                    start_time=core.start_time,end_time=core.end_time,duration=core.duration,reward_info=state["official_info"],messages=native)
    state.update(id=sim_id,task_id=task.id,trial=trial,seed=seed,expected_handoff=handoff,authorized=consent,
                 ending=ending_of(core,calls,text,usage["completion_tokens"]>=1024),model_tokens=generated_tokens,
                 total_prompt_tokens=prompt_tokens,presence_penalty=penalty,runtime_guardrail=guard,reminder=reminder)
    return native_sim,state


def run(args):
    out=destination(args.output_dir)
    out.mkdir(parents=True,exist_ok=False)
    runtime_env(out)
    from local_service_v2 import LocalService
    import tau2_bridge
    if args.tasks:
        tasks=load_file(args.tasks,"blind")
    else:
        tasks=tau2_bridge.load_tasks(sorted(read_ids("test.txt")),allow_test=True)
    n=args.trials or (4 if args.tasks else 8)
    rng=random.Random(300)
    seeds=[rng.randint(0,1_000_000) for _ in range(n)]
    service=LocalService(args.server_manifest,args.identity,args.weight_sha256,out)
    jobs=[(t,trial,seed) for t in tasks.values() for trial,seed in enumerate(seeds)]
    def play(job):
        return execute(*job,args.penalty,args.reminder,args.runtime_guardrail,service)
    settings=dict(identity=args.identity,weight=service.manifest["weight"],penalty=args.penalty,top_k=20,
                  runtime_guardrail=args.runtime_guardrail,reminder=args.reminder,trials=n,server_sha256=sha(args.server_manifest),
                  task_source_sha256=sha(args.tasks or ROOT/"data/splits/test.txt"))
    # Stream both products. A failed request cannot silently decrease a panel's denominator.
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool, gzip.open(out/"structured.partial.gz","wt",encoding="utf-8") as structured, (out/"results.partial.json").open("w") as native:
        native.write('{"info":'+json.dumps(settings)+',"tasks":'+json.dumps([t.model_dump(mode="json") for t in tasks.values()])+',"simulations":[')
        for i,(sim,row) in enumerate(pool.map(play,jobs)):
            native.write(("," if i else "")+json.dumps(sim,ensure_ascii=False))
            structured.write(json.dumps(row,ensure_ascii=False)+"\n")
        native.write("]}")
    service.attest()
    (out/"structured.partial.gz").rename(out/"structured.jsonl.gz")
    (out/"results.partial.json").rename(out/"results.json")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir",type=Path,required=True)
    ap.add_argument("--server-manifest",type=Path,required=True)
    ap.add_argument("--identity",choices=["base","t02","strict","data","rft"],required=True)
    ap.add_argument("--weight-sha256")
    ap.add_argument("--penalty",type=float,choices=[0.0,2.0],required=True)
    ap.add_argument("--reminder",action="store_true")
    ap.add_argument("--runtime-guardrail",action="store_true")
    ap.add_argument("--tasks",type=Path)
    ap.add_argument("--trials",type=int,choices=[4,8])
    ap.add_argument("--concurrency",type=int,default=32)
    run(ap.parse_args())

