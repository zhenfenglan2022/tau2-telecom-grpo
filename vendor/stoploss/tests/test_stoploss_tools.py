import ast
import copy
import json
import os
import re
import sys
from enum import Enum
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

ROOT=Path(__file__).resolve().parents[1]
BFCL_DATA=Path(os.environ.get("STOPLOSS_BFCL_DATA",ROOT/"bfcl"))
sys.path.insert(0,str(ROOT/"scripts"))
import compare_runs as cr
import eval_report as er
import run_bfcl_vllm as bf
import run_stoploss as runner
import serve_stoploss as serve


def message(text="one", finish="tool_calls", args='{"x":1,"y":[3,2]}', names=("pay","transfer"),id="arbitrary"):
    calls=[{"id":id+str(i),"function":{"name":n,"arguments":args}} for i,n in enumerate(names)]
    return {"role":"assistant","content":"###STOP###","tool_calls":None,
            "raw_data":{"created":123,"choices":[{"finish_reason":finish,"message":{"content":text,"tool_calls":calls}}]}}


def sim(m):
    return {"task_id":"t","trial":0,"seed":123,"messages":[m],"reward_info":{"reward":1}}


def test_raw_comparator_compares_original_choices_and_preserves_legacy():
    a=sim(message())
    b=sim(message(args='{ "y":[3,2], "x":1 }',id="random")); b["messages"][0]["raw_data"]["created"]=33
    assert cr.compare([a],[b])["raw_same"]==1
    for m in (message(text="two"),message(finish="length"),message(names=("transfer","pay")),message(args='{"x":1,"y":[2,3]}')):
        r=cr.compare([a],[sim(m)])
        assert r["raw_first_diff"]==[1] and r["same"]==1
    missing=message();del missing["raw_data"]
    assert cr.compare([a],[sim(missing)])["raw_incomparable"]==1
    empty=message();empty["raw_data"]["choices"]=[]
    assert cr.compare([sim(empty)],[sim(empty)])["raw_incomparable"]==1


def test_exact_comparison_whitelist():
    note={"solo_protocol":"auto","tool_choice":"auto","text_turn_ends_episode":True,"max_retries":0}
    old=dict(path="old",seed=300,protocol_notes=[note],llm_args={"temperature":1},num_trials=8,max_steps=200,max_errors=10)
    new={**old,"path":"new","llm_args":{"temperature":1,"extra_body":{"top_k":20}}}
    allowed={"llm_args":{"from":old["llm_args"],"to":new["llm_args"]}}
    er.check_comparable(old,new,allowed)
    for bad in ({**new,"max_steps":199},{**new,"seed":42},{**new,"llm_args":{"temperature":0}},
                {**new,"protocol_notes":[]},{**new,"api_base":"remote"}):
        with pytest.raises(SystemExit):
            er.check_comparable(old,bad,allowed)
    with pytest.raises(SystemExit):
        er.check_comparable(old,new)


def test_httpx_probe_only_first_matching_post_and_no_header(tmp_path):
    count=0
    def transport(req):
        nonlocal count
        count+=1
        return httpx.Response(200,json={"id":f"chatcmpl-{count}","choices":[{"message":{"content":"ok"}}]})
    wire=tmp_path/"wire.json"
    with httpx.Client(transport=httpx.MockTransport(transport)) as c, runner.capture_first(wire,8000):
        for url in ("http://localhost:8001/v1/chat/completions","http://foreign.invalid:8000/v1/chat/completions",
                    "http://localhost:8000/other"):
            c.post(url,json={"model":"wrong"})
        c.get("http://localhost:8000/v1/chat/completions")
        assert not wire.exists()
        c.post("http://127.0.0.1:8000/v1/chat/completions",json={"model":"first","stream":False},headers={"Authorization":"test-secret"})
        c.post("http://127.0.0.1:8000/v1/chat/completions",json={"model":"second"})
    item=json.loads(wire.read_bytes())
    assert item["request"]=={"model":"first","stream":False} and item["response_id"]=="chatcmpl-5"
    assert "Authorization" not in wire.read_text() and "test-secret" not in wire.read_text()


def test_real_tau2_and_litellm_wire(tmp_path,monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP","True")
    monkeypatch.setenv("OPENAI_API_KEY","local-test-placeholder")
    monkeypatch.setenv("HOSTED_VLLM_API_KEY","local-test-placeholder")
    import run_tau2
    from tau2.domains.telecom.environment import get_environment,get_tasks
    from tau2.runner.build import build_agent
    env=get_environment(solo_mode=True)
    policy=env.get_policy()
    task=next(t for t in get_tasks("full") if t.id==runner.PROBE_TASK)
    def transport(client,request,*args,**kwargs):
        assert request.url.host=="127.0.0.1" and request.method=="POST"
        return httpx.Response(200,request=request,json={"id":"chatcmpl-offline","object":"chat.completion","created":0,
              "model":serve.SERVED,"choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"ok"}}],
              "usage":{"prompt_tokens":12,"completion_tokens":1,"total_tokens":13}})
    monkeypatch.setattr(httpx.Client,"send",transport)
    control=None
    for group,enabled in (("A0",False),("A",True),("B",True)):
        argv=runner.arguments("probe",group,2.0,8000,tmp_path)
        params=json.loads(argv[argv.index("--agent-llm-args")+1])
        agent=build_agent("llm_agent_solo",env,solo_mode=True,task=task,llm="hosted_vllm/"+serve.SERVED,llm_args=params)
        agent.set_seed(13709)
        origin=agent.system_prompt
        path=tmp_path/(group+".json")
        with runner.reminder_enabled(enabled),runner.capture_first(path,8000):
            rendered=agent.system_prompt
            assert rendered==(origin.replace(policy,policy+"\n\n"+runner.REMINDER,1) if enabled else origin)
            reply,_=agent.generate_next_message(None,agent.get_init_state())
            assert reply.content=="###STOP###"
        assert env.get_policy()==agent.domain_policy==policy and agent.system_prompt==origin
        wire=json.loads(path.read_bytes())
        assert wire["request"]["messages"][0]["content"]==rendered
        assert {"make_payment","resume_line","transfer_to_human_agents","done"} <= {t["function"]["name"] for t in wire["request"]["tools"]}
        assert wire["request"]["messages"][1]["content"]==run_tau2.NEUTRAL_USER_MESSAGE
        assert wire["request"]["seed"]==13709
        runner.verify_wire(wire,2.0,enabled,policy,task.ticket,control)
        if group=="A0":
            control=wire
            tokenizer=Path(sys.prefix)/"upstream/Qwen3.5-2B-tokenizer"
            if not tokenizer.is_dir():
                tokenizer=Path("/root/ai/cache/hf/hub/models--Qwen--Qwen3.5-2B/snapshots/15852e8c16360a2fea060d615a32b45270f8a8fc")
            log=tmp_path/"sampling-fixture.log"
            log.write_text("Received request chatcmpl-offline: SamplingParams("
                           +", ".join(f"{k}={v}" for k,v in runner.sampling(2.0).items())+")")
            assert "chatcmpl-offline" in runner.verify_effective(wire,{"log":str(log),"model_path":str(tokenizer)},2.0)


def test_smoke_and_formal_selection(tmp_path):
    assert serve.sha(ROOT/"data/splits/smoke-stoploss.txt")==runner.SMOKE_SHA
    for stage,n,conc,permitted in (("probe","1","1",False),("smoke","4","32",False),("formal","8","32",True)):
        a=runner.arguments(stage,"A",1,8000,tmp_path)
        assert a[a.index("--num-trials")+1]==n and a[a.index("--max-concurrency")+1]==conc
        assert a[a.index("--seed")+1]=="300" and ("--allow-test" in a)==permitted
        assert Path(a[a.index("--save-to")+1]).is_absolute()


def test_launcher_requires_free_port_and_engine_matches(monkeypatch):
    monkeypatch.setattr(serve.sys,"platform","linux")
    monkeypatch.setattr(serve,"listener_inodes",lambda p:{"123"})
    with pytest.raises(RuntimeError,match="already"):
        serve.require_free(8000)
    log="(EngineCore pid=62774) INFO [core.py:133] Initializing a V1 LLM engine (v0.32.0) with config: model='/m/t02', tokenizer='/model'"
    assert serve.parse_engine(log)==(62774,"0.32.0","/m/t02")
    for l in ("API server ready",log+"\n"+log.replace("/m/t02","/m/base")):
        with pytest.raises(RuntimeError):
            serve.parse_engine(l)


def official_converter(ref):
    # Execute only the pinned upstream two conversion functions, without importing its SDK dependencies.
    mod=ast.parse((ref/"utils.py").read_text())
    fns=[node for node in mod.body if isinstance(node,ast.FunctionDef) and node.name in {"convert_to_tool","_cast_to_openai_type"}]
    constants=ast.parse((ref/"type_mappings.py").read_text())
    assignment=next(n for n in constants.body if isinstance(n,ast.Assign) and n.targets[0].id=="GORILLA_TO_OPENAPI")
    kinds={node.attr for f in fns for node in ast.walk(f) if isinstance(node,ast.Attribute) and isinstance(node.value,ast.Name) and node.value.id=="ModelStyle"}
    ns={"ModelStyle":Enum("ModelStyle",list(kinds)),"GORILLA_TO_OPENAPI":ast.literal_eval(assignment.value),
        "copy":copy,"re":re,"json":json}
    exec(compile(ast.Module(body=fns,type_ignores=[]),str(ref/"utils.py"),"exec"),ns)
    return lambda f:ns["convert_to_tool"](f,ns["GORILLA_TO_OPENAPI"],ns["ModelStyle"].OPENAI_COMPLETIONS)


def test_all_bfcl_tools_equal_pinned_official_source():
    data=BFCL_DATA
    reference=official_converter(data/"reference")
    n=0
    for category,row in bf.load_cases(data):
        obj=bf.request_body(row,"local")
        assert obj["tools"]==reference(row["function"]),row["id"]
        assert obj["messages"]==row["question"][0] and obj["temperature"]==0 and obj["max_tokens"]==1024
        assert obj["chat_template_kwargs"]=={"enable_thinking":False}
        n+=1
    assert n==840


def test_bfcl_raw_response_and_failure(monkeypatch):
    case=next(bf.load_cases(BFCL_DATA))
    from io import BytesIO
    class Response(BytesIO):
        status=200
    raw={"id":"bf-1","choices":[{"finish_reason":"tool_calls","message":{"content":None,"tool_calls":[{"id":"call-1"}]}}]}
    def open_ok(req,timeout):
        assert json.loads(req.data)["messages"]==case[1]["question"][0]
        return Response(json.dumps(raw).encode())
    monkeypatch.setattr(bf.urllib.request,"build_opener",lambda *args:SimpleNamespace(open=open_ok))
    got=bf.infer(case,"http://127.0.0.1:8000/v1/chat/completions","local")
    assert got["raw_response"]==raw and got["finish_reason"]=="tool_calls" and got["response_id"]=="bf-1"
    assert got["content"] is None and got["tool_calls"]==[{"id":"call-1"}] and got["error"] is None


def test_cli_probe_with_real_trial_and_mock_completion(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("XDG_CACHE_HOME","TMPDIR","HF_HUB_OFFLINE","LITELLM_LOCAL_MODEL_COST_MAP","PYTHONDONTWRITEBYTECODE"):
        monkeypatch.setenv(name,os.environ.get(name,""))
    monkeypatch.setenv("HOSTED_VLLM_API_KEY","local-test-placeholder")
    monkeypatch.setenv("OPENAI_API_KEY","local-test-placeholder")
    monkeypatch.setattr(sys,"argv",[sys.argv[0]])
    monkeypatch.setattr(runner,"attest",lambda *args: [100])
    tok=Path(sys.prefix)/"upstream/Qwen3.5-2B-tokenizer"
    if not tok.is_dir():
        tok=Path("/root/ai/cache/hf/hub/models--Qwen--Qwen3.5-2B/snapshots/15852e8c16360a2fea060d615a32b45270f8a8fc")
    log=tmp_path/"offline-sampling.log"
    manifest=tmp_path/"offline-server.json"
    manifest.write_text(json.dumps({"port":8000,"model_path":str(tok),"log":str(log)}))
    def reply(client,request,*args,**kwargs):
        assert request.method=="POST" and request.url.host=="127.0.0.1"
        rid="chatcmpl-phase1-fixture"
        body=json.loads(request.read())
        assert "make_payment" in {t["function"]["name"] for t in body["tools"]}
        log.write_text("Received request "+rid+": params: SamplingParams("+", ".join(
            f"{k}={body[k]}" for k in runner.sampling(2.0))+")")
        return httpx.Response(200,request=request,json={"id":rid,"model":serve.SERVED,"object":"chat.completion","created":0,
             "choices":[{"index":0,"finish_reason":"tool_calls","message":{"role":"assistant","content":None,"tool_calls":[
                 {"type":"function","id":"call-fake","function":{"name":"done","arguments":"{}"}}]}}],
             "usage":{"prompt_tokens":8,"completion_tokens":1,"total_tokens":9}})
    monkeypatch.setattr(httpx.Client,"send",reply)
    control=None
    for group in ("A0","A","B"):
        out=tmp_path/group
        runner.run(SimpleNamespace(out=out,server_manifest=manifest,group=group,stage="probe",reminder=group!="A0",
                                   allow_test=False,penalty=2.0,a0_control=control,verified_probe=None,smoke_decision=None))
        proof=json.loads((out/"run_manifest.json").read_bytes())
        assert proof["verified"] and proof["results_sha256"]==serve.sha(out/"tau2/results.json")
        assert proof["first_request_sha256"]==serve.sha(out/"first_request.json")
        assert proof["trial_seed"]!=300
        if group=="A0":
            control=out/"first_request.json"


