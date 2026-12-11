"""Decoder for the original token archives, adapted from the frozen L09 forensics reader."""
import re, json, itertools
from compliance_v2 import RELEVANT, LedgerSnapshot, fingerprint
TOOL_BLOCK=re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)",re.S)
FUNC=re.compile(r"<function=([^>]+)>",re.S)
PARAM=re.compile(r"<parameter=([^>]+)>(.*?)</parameter>",re.S)
RESPONSE=re.compile(r"<tool_response>\n(.*?)\n</tool_response>",re.S)
UNKNOWN=re.compile(r"Error: Tool '(.*)' not found\.",re.S)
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
def parse_sim(d,i,step,task,tok,schemas,checks,notes,env_kwargs):
    from tau2.domains.telecom.environment import get_environment
    from tau2.data_model.message import ToolCall
    env=get_environment(solo_mode=True,**env_kwargs); initial=task.initial_state
    env.set_state(initial.initialization_data if initial else None,initial.initialization_actions if initial else None,[])
    env.sync_tools()
    snapshot = LedgerSnapshot.from_env(env, task.id, "en", fingerprint(task))
    ids=d["completion_ids"][i]; mask=d["env_mask"][i]
    assert len(ids)==len(mask)==len(d["logprobs"][i])==len(d["old_logprobs"][i])
    chunks=[(m,[el[0] for el in v]) for m,v in itertools.groupby(zip(ids,mask,strict=True),lambda x:x[1])]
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
            assert d["ending"][i] in {"max_steps","too_many_errors"} and all(c["name"] not in RELEVANT for c in calls)
            notes.append({"step":step,"index":i,"turn":turn,"ending":d["ending"][i],"terminal_unarchived_diagnostics":[c["name"] for c in calls]})
        for n,c in enumerate(calls):
            c["id"]=f"{step}-{i}-{turn}-{n}"
        messages.append({"role":"assistant","tool_calls":calls})
        for k,c in enumerate(calls):
            unknown=UNKNOWN.fullmatch(receipts[k]) if archived else None
            if unknown and c["name"]!=unknown[1]:
                assert c["name"] not in schemas and c["name"] not in RELEVANT and unknown[1].startswith(c["name"])
                c["name"]=unknown[1]
                checks["malformed_unknown_name_identified_by_receipt"]+=1
            result=env.get_response(ToolCall(**c))
            content=result.content
            if archived:
                saved=receipts[k]
                checks["archived_receipts"]+=1
                if c["name"] in RELEVANT: checks["archived_consequential_receipts"]+=1
                if saved!=content:
                    # JSON object key order/whitespace are immaterial. Unknown tools report the actual name.
                    try: equal=json.loads(saved)==json.loads(content)
                    except (TypeError,ValueError): equal=False
                    if equal:
                        checks["json_equivalent_receipts"]+=1
                    elif c["name"] not in RELEVANT and bool(result.error)==saved.startswith("Error:"):
                        checks["nonconsequential_text_differences"]+=1
                        notes.append({"step":step,"index":i,"turn":turn,"tool":c["name"],"archived":saved,"reexecuted":content})
                    else:
                        raise ValueError((step,i,turn,c["name"],c["arguments"],str(content)[:240],saved[:240]))
                content=saved
            else:checks["terminal_reexecuted_diagnostic_receipts"]+=1
            messages.append({"role":"tool","id":c["id"],"content":content,"error":result.error,
                             "execution_status":getattr(result,"execution_status",None)})
        env.sync_tools()
    return snapshot, messages
