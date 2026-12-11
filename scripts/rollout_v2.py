"""T02 token-preserving multi-turn generation with episode-local reward and receipts."""
import statistics
from collections import Counter
from uuid import uuid4
from episode_v2 import EpisodeCore
from rollout import CallParser, ending_of, render_prompt, tool_suffix_ids
from tau2_bridge import prompt_messages
from run_eval_v2 import expected

TURN_MAX = 1024
BUDGET = 22321


def collect(kits, tokenizer, generate, *, mode="r3_compliant", max_episode_tokens=BUDGET, per_turn=TURN_MAX,
            stop_ids=(), parser=None):
    if mode not in ("official","r3_compliant") or not kits:
        raise ValueError("invalid reward mode or empty batch")
    parse = parser or CallParser(tokenizer,kits[0].tool_schemas)
    stops = set(stop_ids) | {tokenizer.eos_token_id}
    cores=[EpisodeCore(k) for k in kits]
    records=[]
    for core in cores:
        core.reset()
        handoff,authorized=expected(core.kit.task)
        records.append(dict(id=str(uuid4()),expected_handoff=handoff,authorized=authorized,
                            prompt_ids=render_prompt(tokenizer,core.kit),completion_ids=[],env_mask=[],logprobs=[],
                            messages=prompt_messages(core.kit),generated_token_ids=[],turn_lengths=[],turn_last_ids=[],wrote_call_at_cap=0,
                            task_id=core.kit.task.id))
    active=list(range(len(kits)))
    while active:
        next_round=[]
        for i in active:
            rec=records[i]
            if len(rec["completion_ids"])+per_turn > max_episode_tokens:
                rec["ending"]="budget"
            else:
                next_round.append(i)
        if not next_round:
            break
        contexts=[records[i]["prompt_ids"]+records[i]["completion_ids"] for i in next_round]
        responses=generate(contexts)
        active=[]
        for i,(ids,logprobs) in zip(next_round,responses,strict=True):
            core,rec=cores[i],records[i]
            ids,logprobs=list(ids),list(logprobs)
            if len(ids)!=len(logprobs) or len(ids)>per_turn:
                raise ValueError("generated token and logprob length mismatch or turn limit exceeded")
            rec["completion_ids"].extend(ids)
            rec["generated_token_ids"].append(ids)
            rec["env_mask"].extend([1]*len(ids))
            rec["logprobs"].extend(logprobs)
            rec["turn_lengths"].append(len(ids))
            rec["turn_last_ids"].append(ids[-1] if ids else None)
            capped=len(ids)==per_turn and ids[-1] not in stops
            text=tokenizer.decode(ids,skip_special_tokens=True)
            calls=parse(text)
            rec["wrote_call_at_cap"]+=int(bool(calls) and capped)
            results=core.step(calls,raw_text=text)
            rec["messages"].append(dict(role="assistant",content=text,tool_calls=calls))
            dispatched=core.turns[-1]["calls"]
            executed=[c for c in dispatched if c["execution_status"]!="cancelled_by_done"]
            tool_messages=[]
            for call,result in zip(executed,results,strict=True):
                if result.id!=call["call_id"]:
                    raise ValueError("tool receipt order changed")
                msg=dict(role="tool",name=call["tool_name"],content=result.content,tool_call_id=result.id)
                tool_messages.append(msg)
                rec["messages"].append(msg)
            if core.done:
                rec["ending"]=ending_of(core,calls,text,capped)
                continue
            suffix=([tokenizer.eos_token_id] if capped else [])+tool_suffix_ids(tokenizer,tool_messages)
            rec["completion_ids"].extend(suffix)
            rec["logprobs"].extend([0.0]*len(suffix))
            rec["env_mask"].extend([0]*len(suffix))
            active.append(i)
    for rec,core in zip(records,cores,strict=True):
        budget=rec["ending"]=="budget"
        rec.update(core.record(budget))
        rec.update(num_turns=len(rec["turn_lengths"]),model_tokens=sum(rec["env_mask"]),
                   prompt_tokens=len(rec["prompt_ids"]),completion_tokens=len(rec["completion_ids"]),
                   reward=0 if budget else rec["O" if mode=="official" else "R3"],reward_info=rec["official_info"])
        if rec["model_tokens"]!=sum(rec["turn_lengths"]) or len(rec["env_mask"])!=len(rec["logprobs"]) or len(rec["logprobs"])!=rec["completion_tokens"]:
            raise ValueError("unaligned episode token arrays")
    for tid in {r["task_id"] for r in records}:
        members=[r for r in records if r["task_id"]==tid]
        values=[r["reward"] for r in members]
        for r in members:
            r.update(group_mean=statistics.mean(values),group_sd=statistics.stdev(values) if len(values)>1 else 0)
    return records


TRAIN_FIELDS = ("task_id","prompt_ids","completion_ids","env_mask","logprobs","reward","reward_info","ending",
                "num_turns","turn_lengths","turn_last_ids","wrote_call_at_cap")


def trainer_batch(rows):
    return {k:[r[k] for r in rows] for k in TRAIN_FIELDS}

