"""Train T03 with the frozen T02 sampling, optimization and checkpoint contract."""
import argparse
import json
import time
from pathlib import Path
from t03_io import BASE, BASE_SHA, ROOT, atomic_rows, destination, freeze_visual, runtime_env, sha
from task_data_v2 import schedule, training_tasks
from phase1a_preflight import native_parser_gate

CONFIG=dict(use_vllm=True,vllm_mode="colocate",vllm_gpu_memory_utilization=0.3,vllm_max_model_length=32768,
            max_completion_length=22321,generation_kwargs={"max_tokens":1024},temperature=1.0,top_p=1.0,top_k=0,
            chat_template_kwargs={"enable_thinking":False},num_generations=8,bf16=True,seed=42,
            per_device_train_batch_size=1,gradient_accumulation_steps=32,steps_per_generation=32,
            max_steps=20,learning_rate=1e-6,lr_scheduler_type="constant",warmup_steps=0,beta=0.001,
            loss_type="dapo",gradient_checkpointing=True,mask_truncated_completions=False,
            vllm_importance_sampling_correction=True,vllm_importance_sampling_mode="token_truncate",
            vllm_importance_sampling_clip_max=3.0,shuffle_dataset=False,logging_steps=1,
            logging_nan_inf_filter=False,save_strategy="steps",save_steps=10,save_only_model=False,
            save_total_limit=2,report_to="none",log_completions=False)


def train(args):
    out=destination(args.output_dir)
    native_parser_gate()
    out.mkdir(parents=True,exist_ok=False)
    runtime_env(out)
    from datasets import Dataset
    from transformers import AutoTokenizer
    from trl import GRPOConfig
    from episode_v2 import task_kit
    from compliance_v2 import fingerprint
    from rollout import render_prompt
    from rollout_v2 import collect, trainer_batch
    from train_grpo import make_trainer_class, guard_prefix_cache_reset, reward_from_rollout
    source=Path(args.schedule)
    groups=schedule(source)
    tasks=training_tasks(groups,args.synthetic_tasks)
    if sha(BASE/"model.safetensors-00001-of-00001.safetensors")!=BASE_SHA:
        raise ValueError("base weight digest mismatch")
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    kits={t:task_kit(v) for t,v in tasks.items()}
    lengths={t:len(render_prompt(tok,k)) for t,k in kits.items()}
    if max(lengths.values())+CONFIG["max_completion_length"]>CONFIG["vllm_max_model_length"]:
        raise ValueError("episode plus prompt exceeds vLLM context")
    kept=[]
    def rollout_func(prompts,trainer):
        step=trainer.state.global_step+1
        ids=[p[-1]["content"] for p in prompts]
        if ids!=[t for t in groups[step-1] for _ in range(8)]:
            raise ValueError(f"TRL prompts do not match step {step}")
        def generate(contexts):
            _,ids,probs,_,_=trainer.vllm_generation.generate(prompts=contexts,images=None,num_generations=1)
            return [(list(row),[p[0] for p in token_probs]) for row,token_probs in zip(ids,probs,strict=True)]
        start=time.monotonic()
        rows=collect([kits[t] for t in ids],tok,generate,mode=args.reward_mode,stop_ids=trainer.eos_token_ids)
        for index,row in enumerate(rows):
            row.update(step=step,index=index,trial=index%8,reward_mode=args.reward_mode)
        atomic_rows(out/"rollouts"/f"step-{step:04d}-structured.jsonl.gz",rows)
        batch=trainer_batch(rows)
        batch["seconds"]=[round(time.monotonic()-start,2)]*len(rows)
        kept.append(batch)
        return batch
    config=GRPOConfig(output_dir=str(out),**CONFIG)
    dataset=Dataset.from_list([{"prompt":[{"role":"user","content":t}]} for g in groups for t in g])
    trainer=make_trainer_class()(model=str(BASE),args=config,train_dataset=dataset,processing_class=tok,
                                reward_funcs=reward_from_rollout,rollout_func=rollout_func)
    trainer.kept,trainer.prompt_lengths,trainer.run_dir=kept,lengths,out
    trainable,frozen=freeze_visual(trainer.model)
    guard_prefix_cache_reset(trainer)
    (out/"schedule.json").write_text(json.dumps(groups,indent=2))
    (out/"run_config.json").write_text(json.dumps(dict(config=config.to_dict(),reward_mode=args.reward_mode,
        schedule_sha256=sha(source),task_fingerprints={t:fingerprint(k.task) for t,k in kits.items()},
        base_sha256=BASE_SHA,trainable=trainable,frozen=frozen),indent=2,default=str))
    trainer.train()
    for n in (10,20):
        folder=out/f"checkpoint-{n}"
        if not all((folder/key).is_file() for key in ("optimizer.pt","scheduler.pt","trainer_state.json")):
            raise RuntimeError(f"incomplete checkpoint {n}")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reward-mode",choices=["official","r3_compliant"],default="r3_compliant")
    ap.add_argument("--schedule",type=Path,default=ROOT/"data/t02_schedule.json")
    ap.add_argument("--synthetic-tasks",type=Path)
    ap.add_argument("--output-dir",type=Path,required=True)
    train(ap.parse_args())

