"""Balance verified Base successes by task and train Qwen on model-generated tokens."""
import argparse
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path
from t03_io import BASE, BASE_SHA, ROOT, destination, freeze_visual, read_rows, runtime_env, sha
from task_data_v2 import schedule
from weights_v2 import weights, model_shapes, validate_inference_shapes


def example(row):
    prompt,completion,mask=row["prompt_ids"],row["completion_ids"],row["env_mask"]
    if len(completion)!=len(mask) or any(type(x)!=int or x not in (0,1) for x in mask):
        raise ValueError("invalid token mask")
    # Verify each consecutive assistant span against that turn's independent
    # vLLM response. This catches a shifted mask even when totals are identical.
    from itertools import groupby
    spans=[[token for token,_ in group] for role,group in groupby(zip(completion,mask,strict=True),key=lambda p:p[1]) if role]
    if spans!=[x for x in row["generated_token_ids"] if x] or [len(v) for v in row["generated_token_ids"]]!=row["turn_lengths"]:
        raise ValueError("assistant spans disagree with original engine token IDs")
    return dict(input_ids=prompt+completion,labels=[-100]*len(prompt)+[token if m else -100 for token,m in zip(completion,mask,strict=True)])


def select(folder,groups,cap=4):
    source=ROOT/"data/t02_schedule.json"
    selected=[]
    no_positive=[]
    pos_by_task={}
    expected_files={f"step-{n:04d}-structured.jsonl.gz" for n in range(1,21)}
    if {p.name for p in folder.glob("step-*-structured.jsonl.gz")}!=expected_files:
        raise ValueError("RFT requires all 20 sample archives")
    digest=sha(source)
    for step,group in enumerate(groups,1):
        rows=list(read_rows(folder/f"step-{step:04d}-structured.jsonl.gz"))
        if len(rows)!=32:
            raise ValueError(f"RFT sample step {step} incomplete")
        for j,tid in enumerate(group):
            candidates=[]
            for trial,r in enumerate(rows[j*8:(j+1)*8]):
                if (r["step"],r["index"],r["trial"],r["task_id"],r["source_weight_sha256"],r["schedule_sha256"])!=(step,j*8+trial,trial,tid,BASE_SHA,digest):
                    raise ValueError("RFT sample identity or provenance mismatch")
                if r["R3"]!=int(r["O"]==1 and not any((r["V1"],r["V2"],r["V3"],r["ending"]=="budget"))):
                    raise ValueError("inconsistent R3 in archive")
                if r["R3"]==1:
                    candidates.append(r)
            pos_by_task[tid]=len(candidates)
            if not candidates:
                no_positive.append(tid)
            # Seed is per task, so file ordering cannot change the retained sample.
            rng=random.Random(int.from_bytes(hashlib.sha256(("42/"+tid).encode()).digest()[:8],"big"))
            for r in rng.sample(candidates,min(cap,len(candidates))):
                selected.append((tid,r["trial"],example(r)))
    stats=dict(total_tasks=len(pos_by_task),zero_positive_tasks=len(no_positive),zero_positive_ids=no_positive,
               positive_by_task=pos_by_task,selected_trajectories=len(selected),
               effective_assistant_tokens=sum(sum(v!=-100 for v in ex["labels"]) for _,_,ex in selected),
               selected_trials=[[t,i] for t,i,_ in selected],cap_per_task=cap)
    return [ex for _,_,ex in selected],stats


def verify_checkpoint(folder,base,*,production=True):
    from transformers import AutoConfig,AutoTokenizer
    actual,expected=AutoConfig.from_pretrained(folder,local_files_only=True),AutoConfig.from_pretrained(base,local_files_only=True)
    if actual.architectures!=["Qwen3_5ForConditionalGeneration"] or actual.architectures!=expected.architectures:
        raise ValueError("unsupported vLLM architecture")
    actual_shapes,base_shapes=model_shapes(folder),model_shapes(base)
    omitted=validate_inference_shapes(actual_shapes,base_shapes)
    tok=AutoTokenizer.from_pretrained(folder,local_files_only=True)
    original=AutoTokenizer.from_pretrained(base,local_files_only=True)
    if tok.chat_template!=original.chat_template or tok.get_vocab()!=original.get_vocab():
        raise ValueError("tokenizer or template changed")
    if production:
        from importlib.metadata import version
        if version("vllm")!="0.32.0":
            raise ValueError("vLLM 0.32.0 required for deployment")
    return dict(architecture=actual.architectures[0],tensor_count=len(actual_shapes),omitted_mtp_tensors=omitted,weights=weights(folder))


def train(args):
    from phase1a_preflight import native_parser_gate
    out=destination(args.output_dir)
    native_parser_gate()
    out.mkdir(parents=True,exist_ok=False)
    runtime_env(out)
    if weights(BASE)["sha256"]!=BASE_SHA:
        raise ValueError("incorrect Base revision/weights")
    from datasets import Dataset
    from transformers import (AutoTokenizer,Qwen3_5ForConditionalGeneration,Trainer,TrainingArguments,
                              default_data_collator,set_seed)
    set_seed(42)
    examples,stats=select(args.samples,schedule(ROOT/"data/t02_schedule.json"))
    if not examples:
        raise ValueError("no positive trajectories")
    model=Qwen3_5ForConditionalGeneration.from_pretrained(BASE,dtype="float32",local_files_only=True)
    stats["trainable"],stats["frozen"]=freeze_visual(model)
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    config=TrainingArguments(output_dir=str(out),learning_rate=1e-6,lr_scheduler_type="constant",num_train_epochs=1,
            per_device_train_batch_size=1,gradient_accumulation_steps=8,bf16=True,gradient_checkpointing=True,
            seed=42,save_strategy="no",report_to="none",logging_steps=1)
    trainer=Trainer(model=model,args=config,train_dataset=Dataset.from_list(examples),data_collator=default_data_collator,
                    processing_class=tok)
    start=time.monotonic()
    trainer.train()
    stats.update(optimizer_steps=trainer.state.global_step,train_seconds=time.monotonic()-start,source_sha256=BASE_SHA)
    final=out/"final"
    trainer.save_model(str(final))
    tok.save_pretrained(final)
    for fname in ("preprocessor_config.json","video_preprocessor_config.json"):
        if (BASE/fname).is_file():
            import shutil
            shutil.copyfile(BASE/fname,final/fname)
    stats["checkpoint"]=verify_checkpoint(final,BASE)
    (out/"rft_stats.json").write_text(json.dumps(stats,indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples",type=Path,required=True)
    ap.add_argument("--output-dir",type=Path,required=True)
    train(ap.parse_args())

