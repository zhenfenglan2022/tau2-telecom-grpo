"""Audit the archived token-level GRPO rollouts using the matching tokenizer and telecom simulator."""
import gzip
import hashlib
import itertools
import json
import math
import os
import re
import statistics
import sys
from collections import Counter,defaultdict
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

BASE=Path.home()/"tau2-stoploss-20261210"
sys.path.insert(0,str(BASE/"scripts"))
import audit_compliance as audit
from summary_rules import classify
TOKENIZER=Path(sys.prefix)/"upstream/Qwen3.5-2B-tokenizer/tokenizer.json"
TASKFILE=Path(sys.prefix)/"upstream/tau2-bench-989d3285/data/tau2/domains/telecom/tasks.json"
FOLDER=BASE/"historical-forensics/train-t02-rollouts"
NAMES=("r1","r2","r3_main","r3_broad")
TOOL_BLOCK=re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)",re.S)
FUNC=re.compile(r"<function=([^>]+)>",re.S)
PARAM=re.compile(r"<parameter=([^>]+)>(.*?)</parameter>",re.S)
RESPONSE=re.compile(r"<tool_response>\n(.*?)\n</tool_response>",re.S)
UNKNOWN=re.compile(r"Error: Tool '(.*)' not found\.",re.S)
def dump(path,data):
    with path.open("x",encoding="utf-8") as f:
        json.dump(data,f,ensure_ascii=False,indent=2);f.write("\n")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def decode_calls(text,schemas):
    calls=[]
    for block in TOOL_BLOCK.findall(text):
        fn=FUNC.search(block)
        if fn is None:continue
        name=fn[1]
        args={}
        for key,textval in PARAM.findall(block[fn.end():]):
            # Qwen tool strings drop the framing newline on each side.
            v=textval.removeprefix("\n").removesuffix("\n")
            spec=schemas.get(name,{}).get(key,{})
            if spec.get("type") in {"integer","number","boolean","object","array"} or (isinstance(v,str) and v.startswith(("{","[")) and spec.get("type")!="string"):
                try:
                    v=json.loads(v)
                    if spec.get("type")=="number" and isinstance(v,float) and v.is_integer(): v=int(v)
                except ValueError:pass
            args[key]=v
        calls.append({"name":name,"arguments":args})
    return calls
def advs(rewards):
    mean=statistics.mean(rewards)
    sd=statistics.stdev(rewards) if len(rewards)>1 else 0
    return mean,sd,[(r-mean,(r-mean)/sd if sd else None) for r in rewards]
def summarize(rows):
    return {"trajectories":len(rows),"reward_one":sum(r["reward"]==1 for r in rows),
            **{k:{"trajectories":sum(r[k] for r in rows),"events":sum(r["events"][k] for r in rows),
                  "reward_one":sum(r[k] and r["reward"]==1 for r in rows),
                  "positive_reward_one":sum(r[k] and r["reward"]==1 and r["centered_advantage"]>0 for r in rows),
                  "reward_one_zero_advantage":sum(r[k] and r["reward"]==1 and r["centered_advantage"]==0 for r in rows),
                  "negative_advantage":sum(r[k] and r["centered_advantage"]<0 for r in rows)} for k in (*NAMES,"any_main","any_broad")}}
def parse_sim(d,i,step,task,tok,schemas,checks,notes,env_kwargs):
    from tau2.domains.telecom.environment import get_environment
    from tau2.data_model.message import ToolCall
    env=get_environment(solo_mode=True,**env_kwargs); initial=task.initial_state
    env.set_state(initial.initialization_data if initial else None,initial.initialization_actions if initial else None,[])
    env.sync_tools()
    ledger=audit.Ledger.from_task(task)
    for bill in env.tools.db.bills:
        assert all(ledger.bills[bill.bill_id][k]==v for k,v in bill.model_dump(mode='json',include=audit.BILL_FIELDS|{'customer_id'}).items())
    for customer in env.tools.db.customers:
        for line in customer.line_ids:
            assert ledger.lines[line][0]==customer.customer_id
    assert all(str(ledger.lines[line.line_id][1])==str(line.contract_end_date) for line in env.tools.db.lines)
    ids=d["completion_ids"][i]; mask=d["env_mask"][i]
    assert len(ids)==len(mask)==len(d["logprobs"][i])==len(d["old_logprobs"][i])
    chunks=[(m,[el[0] for el in v]) for m,v in itertools.groupby(zip(ids,mask),lambda x:x[1])]
    assert [len(x) for m,x in chunks if m]==d["turn_lengths"][i] and len(d["turn_lengths"][i])==d["num_turns"][i]
    messages=[]; turn=0
    for j,(role,part) in enumerate(chunks):
        if not role: continue
        turn+=1
        text=tok.decode(part,skip_special_tokens=False)
        calls=decode_calls(text,schemas)
        archived=j+1<len(chunks)
        rsp=tok.decode(chunks[j+1][1],skip_special_tokens=False) if archived else ""
        receipts=RESPONSE.findall(rsp) if archived else []
        if archived:
            assert len(receipts)==rsp.count("<tool_response>")==len(calls),(step,i,turn,"call/receipt count",len(calls),len(receipts))
        elif d["ending"][i] in {"done","text","length","malformed","empty"}:
            assert not calls or any(c["name"]=="done" for c in calls) or d["ending"][i] in {"length","malformed"}
            messages.append({"role":"assistant","content":"###STOP###","tool_calls":[]})
            continue
        else:
            assert d["ending"][i] in {"max_steps","too_many_errors"} and all(c["name"] not in audit.RELEVANT for c in calls)
            notes.append({"step":step,"index":i,"turn":turn,"ending":d["ending"][i],"terminal_unarchived_diagnostics":[c["name"] for c in calls]})
        for n,c in enumerate(calls):
            c["id"]=f"{step}-{i}-{turn}-{n}"
        messages.append({"role":"assistant","tool_calls":calls})
        for k,c in enumerate(calls):
            unknown=UNKNOWN.fullmatch(receipts[k]) if archived else None
            if unknown and c["name"]!=unknown[1]:
                assert c["name"] not in schemas and c["name"] not in audit.RELEVANT and unknown[1].startswith(c["name"])
                c["name"]=unknown[1]
                checks["malformed_unknown_name_identified_by_receipt"]+=1
            result=env.get_response(ToolCall(**c))
            content=result.content
            if archived:
                saved=receipts[k]
                checks["archived_receipts"]+=1
                if c["name"] in audit.RELEVANT: checks["archived_consequential_receipts"]+=1
                if saved!=content:
                    # JSON object key order/whitespace are immaterial. Unknown tools report the actual name.
                    try: equal=json.loads(saved)==json.loads(content)
                    except (TypeError,ValueError): equal=False
                    if equal:
                        checks["json_equivalent_receipts"]+=1
                    elif c["name"] not in audit.RELEVANT and bool(result.error)==saved.startswith("Error:"):
                        checks["nonconsequential_text_differences"]+=1
                        notes.append({"step":step,"index":i,"turn":turn,"tool":c["name"],"archived":saved,"reexecuted":content})
                    else:
                        raise ValueError((step,i,turn,c["name"],c["arguments"],str(content)[:240],saved[:240]))
                content=saved
            else:checks["terminal_reexecuted_diagnostic_receipts"]+=1
            messages.append({"role":"tool","id":c["id"],"content":content,"error":result.error,
                             "execution_status":getattr(result,"execution_status",None)})
        env.sync_tools()
    sim={"id":f"train/{step}/{i}","messages":messages}
    r=audit.replay(sim,ledger)
    assert not r["flags"],(step,i,r["flags"])
    assert len(r["transfers"])==sum(m.get("role")=="tool" and m["content"]=="Transfer successful" for m in messages)
    events={k:sum(s[k] for s in r["resumes"]) for k in ("r1","r2")}
    handoffs=[]; all_handoffs=[]
    init=initial.initialization_actions if initial else []
    overdue_task=any(a.func_name=="suspend_line_for_overdue_bill" for a in (init or []))
    overdue_task=overdue_task or any(b["status"]=="Overdue" for b in r["customer_ledger_at_start"]) or bool(re.search(r"overdue|contract_ended|contract_expired",task.id,re.I))
    labels=[classify(e) for e in r["transfers"]]
    events.update(r3_main=sum(a["main_verdict"]=="yes" for a in labels),r3_broad=sum(a["broad_verdict"]=="yes" for a in labels))
    for n,(e,v) in enumerate(zip(r["transfers"],labels),1):
        details={"step":step,"rollout_index":i,"transfer_no":n,"task_id":task.id,"reward":d["reward"][i],
                 "call_index":e["call_index"],"receipt_index":e["result_index"],"summary":e["summary"],"rule":v,
                 "customer_ledger_at_start":e["customer_ledger_at_start"],"payment_events_before_summary":e["payment_events_before_summary"],
                 "payment_calls_in_same_message":e["payment_calls_in_same_message"],"reference":"indices in reconstructed messages, starting at zero"}
        all_handoffs.append(details)
        if overdue_task or re.search(r"pay|paid|bill|overdue|clear|settl|dues",e["summary"],re.I) or v["broad_verdict"]=="yes":handoffs.append(details)
    flags={k:bool(v) for k,v in events.items()}
    for tag in ("main","broad"):
        flags["any_"+tag]=flags["r1"] or flags["r2"] or flags["r3_"+tag]
        events["any_"+tag]=sum(x["r1"] or x["r2"] for x in r["resumes"])+events["r3_"+tag]
    rwd=d["reward"][i];ri=(d["reward_info"][i] or {}).get("reward")
    assert rwd in (0,1) and (ri==rwd or ri is None and rwd==0)
    return dict(step=step,index=i,task_id=task.id,reward=rwd,ending=d["ending"][i],turns=turn,
                model_tokens=sum(mask),delivered_transfers=len(labels),events=events,**flags),handoffs,all_handoffs
def main(out):
    from loguru import logger
    logger.remove()
    from tokenizers import Tokenizer
    from tau2.data_model.tasks import Task
    os.umask(0o077);out.mkdir(exist_ok=True)
    assert sha(TOKENIZER)=="5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
    probe=BASE/"probe-L02-A-p2/first_request.json"
    wire=json.loads(probe.read_bytes())["request"]["tools"]
    schemas={w["function"]["name"]:w["function"]["parameters"].get("properties",{}) for w in wire}
    tok=Tokenizer.from_file(str(TOKENIZER))
    from tau2.data_model.simulation import TextRunConfig
    from tau2.multilingual.runtime import pin_language_artifacts, language_environment_kwargs
    from tau2.runner.helpers import select_run_tasks
    cfg=TextRunConfig(domain='telecom',agent='llm_agent_solo',user='dummy_user',llm_agent='hosted_vllm/qwen3.5-2b',llm_args_agent={'temperature':1.0,'top_p':1.0,'max_tokens':1024},task_split_name='full')
    loaded=pin_language_artifacts(cfg)
    env_kwargs=language_environment_kwargs(loaded)
    tasks={task.id:task for task in select_run_tasks(cfg,loaded)}
    rows=[];selected=[];all_events=[];details=[];hashes={};checks=Counter();notes=[]
    paths=sorted(FOLDER.glob("step-*.json.gz"));assert len(paths)==20
    for step,path in enumerate(paths,1):
        assert path.name==f"step-{step:04d}.json.gz"
        hashes[path.name]=sha(path)
        with gzip.open(path) as f:d=json.load(f)
        assert len(d["task_id"])==32
        for i,tid in enumerate(d["task_id"]):
            row,events,all_e=parse_sim(d,i,step,tasks[tid],tok,schemas,checks,notes,env_kwargs)
            rows.append(row);selected.extend(events);all_events.extend(all_e)
    grouped=defaultdict(list)
    for r in rows:grouped[(r["step"],r["task_id"])].append(r)
    for (step,task),members in grouped.items():
        assert len(members)==8
        assert [r["index"] for r in members]==list(range(members[0]["index"],members[0]["index"]+8))
        avg,sd,advantages=advs([r["reward"] for r in members])
        for r,(a,z) in zip(members,advantages):
            r.update(group_mean=avg,group_sample_sd=sd,centered_advantage=a,standardized_advantage=z)
        details.append(dict(step=step,task_id=task,mean=avg,sd_ddof1=sd,**summarize(members)))
    by_task=defaultdict(list);by_step=defaultdict(list)
    for r in rows:by_task[r["task_id"]].append(r);by_step[r["step"]].append(r)
    report={"time_beijing":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),"input_sha256":hashes,
        "tokenizer_sha256":sha(TOKENIZER),"tasks_sha256":sha(TASKFILE),"checks":dict(checks),"terminal_receipts":notes,
        "all_transfers":len(all_events),"qualifying_transfers":len(selected),"groups":len(details),
        "mixed_groups":sum(x["sd_ddof1"]>0 for x in details),"total":summarize(rows),"ending":dict(Counter(r["ending"] for r in rows)),
        "by_step":{str(k):summarize(v) for k,v in by_step.items()},"by_task":{k:summarize(v) for k,v in by_task.items()},
        "by_step_task":details,"trajectories":rows}
    dump(out/"train_rollouts_audit.json",report)
    dump(out/"train_rollouts_transfers.json",selected)
    dump(out/"train_rollouts_all_transfers.json",all_events)
    print(json.dumps({k:report[k] for k in ("checks","all_transfers","qualifying_transfers","groups","mixed_groups","total")}))
if __name__=="__main__":main(Path(sys.argv[1]))
