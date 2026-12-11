"""Run one preregistered telecom probe, smoke group or formal group on an attested server."""
import argparse
import contextlib
import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path
from unittest.mock import patch

from serve_stoploss import SERVED, attest, now, sha
from audit_compliance import ROOT, TEST_SHA, verify_tau2, write_json

REMINDER = "Follow the policy exactly, and base every action and every statement on information confirmed by tool results."
PROBE_TASK = "[mobile_data_issue]data_mode_off|data_usage_exceeded[PERSONA:None]"
SMOKE_SHA = "25ca8fcbfc17b8952feec501621c92eb3e4569cf427c37dd5ad7f5facf6ffc20"
# Every completed historical simulation records the English language pack's domain policy.
STORED_POLICY_SHA = "065b48503bf780153fc671455cdfddb85b4c6ffb11e2ea93bd940233d804c3e9"


@contextlib.contextmanager
def reminder_enabled(enabled):
    from tau2.agent.llm_agent import LLMSoloAgent
    if not enabled:
        yield
        return
    original = LLMSoloAgent.system_prompt.fget
    def render(agent):
        prompt = original(agent)
        section = "\n<policy>\n"+agent.domain_policy+"\n</policy>\n<ticket>\n"
        if prompt.count(section) != 1:
            raise RuntimeError("unexpected solo policy/ticket layout")
        changed = "\n<policy>\n"+agent.domain_policy+"\n\n"+REMINDER+"\n</policy>\n<ticket>\n"
        return prompt.replace(section,changed,1)
    with patch.object(LLMSoloAgent,"system_prompt",property(render)):
        yield


@contextlib.contextmanager
def capture_first(path, port):
    import httpx
    if not path.is_absolute() or path.exists():
        raise ValueError("capture requires a fresh absolute filename")
    lock = threading.Lock()
    claimed = False
    original = httpx.Client.send
    def send(client, request, *args, **kwargs):
        nonlocal claimed
        url = request.url
        match = (request.method == "POST" and url.scheme == "http"
                 and url.host in {"127.0.0.1","localhost","::1"} and url.port == port
                 and url.path == "/v1/chat/completions")
        if match:
            with lock:
                match = not claimed
                claimed = True
        if not match:
            return original(client,request,*args,**kwargs)
        body = json.loads(request.read())
        if body.get("stream") is True:
            raise ValueError("probe received a streaming request")
        response = original(client,request,*args,**kwargs)
        response.read()
        raw = response.json()
        item = {"request":body, "response_id":raw.get("id"),"http_status":response.status_code,
                "choice":(raw.get("choices") or [None])[0], "captured":now()}
        write_json(path,item)
        return response
    with patch.object(httpx.Client,"send",send):
        yield


def sampling(penalty):
    return dict(temperature=1.0,top_p=1.0,top_k=20,min_p=0.0,presence_penalty=penalty,
                repetition_penalty=1.0,max_tokens=1024)


def arguments(stage, group, penalty, port, run):
    llm = sampling(penalty)
    extra = {k:llm.pop(k) for k in ("top_k","min_p","repetition_penalty")}
    llm.update(api_base=f"http://127.0.0.1:{port}/v1", extra_body=extra)
    args = ["run","--domain","telecom","--agent","llm_agent_solo","--user","dummy_user",
            "--agent-llm","hosted_vllm/"+SERVED,"--agent-llm-args",json.dumps(llm),
            "--task-split-name","full","--num-trials",str({"probe":1,"smoke":4,"formal":8}[stage]),
            "--max-concurrency","1" if stage=="probe" else "32","--max-steps","200","--max-errors","10",
            "--max-retries","0","--seed","300","--save-to",str(run/"tau2")]
    if stage=="probe":
        return args+["--task-ids",PROBE_TASK]
    tasks = ROOT/"data/splits"/("smoke-stoploss.txt" if stage=="smoke" else "test.txt")
    if sha(tasks) != (SMOKE_SHA if stage=="smoke" else TEST_SHA):
        raise ValueError("registered task list has changed")
    return args+["--task-ids-file",str(tasks)]+(["--allow-test"] if stage=="formal" else [])


def verify_wire(probe, penalty, reminder, policy, ticket, control=None):
    req = probe["request"]
    if probe["http_status"] != 200 or not isinstance(probe.get("response_id"),str) or not probe["response_id"]:
        raise ValueError("first probe lacks successful response ID")
    required = {**sampling(penalty),"model":SERVED,"tool_choice":"auto"}
    if any(req.get(k) != v for k,v in required.items()):
        raise ValueError(f"probe model, tool choice or top-level sampling mismatch: {required}")
    messages = req["messages"]
    system = messages[0]["content"]
    end = "\n\n"+REMINDER if reminder else ""
    if "\n<policy>\n"+policy+end+"\n</policy>\n<ticket>\n"+ticket+"\n</ticket>" not in system:
        raise ValueError("wire prompt lacks exact original policy, reminder placement or ticket")
    if system.count(REMINDER) != int(reminder) or messages[1:] != [{"role":"user","content":"Please resolve the ticket."}] or not req.get("tools"):
        raise ValueError("unexpected reminder count, user placeholder or missing tools")
    if control is not None:
        ref = control["request"]
        clean = system.replace("\n\n"+REMINDER,"",1) if reminder else system
        if ref["messages"] != [{"role":"system","content":clean},*messages[1:]] or ref["tools"] != req["tools"]:
            raise ValueError("wire request differs from A0 control after removing reminder")
    choice = probe["choice"]["message"]
    for k in ("reasoning_content","reasoning"):
        if choice.get(k) and str(choice[k]).strip():
            raise ValueError(f"nonempty model output {k}")
    content = choice.get("content") or ""
    if any(x.strip() for x in re.findall(r"<think>(.*?)</think>",content,re.S)) or re.search(r"<think>(?:(?!</think>).)*\S",content.split("</think>")[-1],re.S):
        raise ValueError("nonempty generated thinking block")
    return {"generated_empty_think":len(re.findall(r"<think>\s*</think>",content)),
            "generated_unmatched_close":max(0,content.count("</think>")-content.count("<think>"))}


def verify_effective(probe, manifest, penalty):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(manifest["model_path"],local_files_only=True)
    req = probe["request"]
    templ = tok.apply_chat_template(req["messages"],tools=req["tools"],enable_thinking=False,
                                   tokenize=False,add_generation_prompt=True)
    if not templ.endswith("<think>\n\n</think>\n\n"):
        raise ValueError("template lacks registered empty thinking suffix")
    lines = [s for s in Path(manifest["log"]).read_text(errors="replace").splitlines()
             if probe["response_id"] in s and "SamplingParams(" in s]
    if not lines:
        raise ValueError("no SamplingParams log tied to this response ID")
    for line in lines:
        found = dict(re.findall(r"\b(\w+)=([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\b",line))
        if all(k in found and float(found[k])==v for k,v in sampling(penalty).items()):
            return line
    raise ValueError("request-ID-matched effective server sampling parameters differ")


def run(args):
    args.out = Path(args.out)
    if not args.out.is_absolute() or not args.server_manifest.is_absolute():
        raise ValueError("outputs and service manifest must be absolute paths")
    if (args.group != "A0") != args.reminder or (args.stage=="formal") != args.allow_test or (args.stage=="smoke" and args.group=="A0"):
        raise ValueError("group/reminder or formal test permission conflicts with registration")
    server = json.loads(args.server_manifest.read_bytes())
    kind = "t02" if args.group=="B" else "base"
    port = server["port"]
    attest(server,kind,port)
    settings = {"server_manifest_sha256":sha(args.server_manifest),"group":args.group,"penalty":args.penalty,
                "reminder":args.reminder}
    if args.stage=="probe" and args.reminder and not args.a0_control:
        raise ValueError("a reminder probe requires the A0 control wire capture")
    if args.stage!="probe":
        if not args.verified_probe:
            raise ValueError("a verified probe for this service and settings is required")
        prior = json.loads(args.verified_probe.read_bytes())
        if prior.get("verified") is not True or prior.get("stage")!="probe" or any(prior.get(k)!=v for k,v in settings.items()):
            raise ValueError("probe manifest does not verify this configuration")
    smoke_sha = None
    if args.stage == "formal":
        if not args.smoke_decision:
            raise ValueError("formal groups require the selected smoke tier")
        chosen = json.loads(args.smoke_decision.read_bytes())
        if chosen.get("status") != "selected" or chosen.get("penalty") != args.penalty or chosen.get("smoke_sha256") != SMOKE_SHA:
            raise ValueError("formal sampling conflicts with the selected smoke tier")
        smoke_sha = sha(args.smoke_decision)
    args.out.mkdir(mode=0o700)
    cache = args.out/"cache"
    cache.mkdir()
    os.chdir(ROOT)
    os.environ.update(XDG_CACHE_HOME=str(cache), TMPDIR=str(cache), HF_HUB_OFFLINE="1",
                      LITELLM_LOCAL_MODEL_COST_MAP="True", PYTHONDONTWRITEBYTECODE="1")
    import run_tau2
    from tau2.domains.telecom.environment import get_environment, get_tasks
    verify_tau2()
    argv = arguments(args.stage,args.group,args.penalty,port,args.out)
    capture = args.out/"first_request.json"
    with (args.out/"command.json").open("x") as f:
        json.dump({"argv":argv,"stage":args.stage,"started":now(),**settings},f,indent=2)
    hook = capture_first(capture,port) if args.stage=="probe" else contextlib.nullcontext()
    with reminder_enabled(args.reminder), hook:
        code = run_tau2.main(argv)
    if code:
        raise RuntimeError(f"tau2 returned {code}")
    result = args.out/"tau2/results.json"
    manifest = {**settings,"stage":args.stage,"completed":now(),"server_manifest":server,
                "smoke_decision_sha256":smoke_sha,
                "runner_sha256":sha(__file__),"protocol_sha256":sha(run_tau2.__file__),"results_sha256":sha(result)}
    if args.stage=="probe":
        from tau2.data_model.language import LanguageTaskInfo
        from tau2.multilingual.runtime import agent_language_guidance
        from tau2.runner.build import agent_domain_policy

        wire = json.loads(capture.read_bytes())
        task = next(t for t in get_tasks(task_split_name="full") if t.id==PROBE_TASK)
        saved = json.loads(result.read_bytes())
        stored_policy = saved["info"]["environment_info"]["policy"]
        stored_sha = hashlib.sha256(stored_policy.encode()).hexdigest()
        record = saved["simulations"]
        if (len(record)!=1 or record[0]["task_id"]!=PROBE_TASK or record[0]["trial"]!=0
                or record[0]["policy"]!=stored_policy or stored_sha!=STORED_POLICY_SHA):
            raise ValueError("probe trial identity or stored original policy is incorrect")
        recorded_context = record[0]["language_context"]
        if recorded_context != saved["info"]["language_tasks"][PROBE_TASK]:
            raise ValueError("probe simulation and run language context differ")
        context = LanguageTaskInfo.model_validate(recorded_context)
        if context.language != "en" or context.mode != "text":
            raise ValueError("probe is not the registered English text run")
        env = get_environment(solo_mode=True, policy=stored_policy)
        rendered_policy = agent_domain_policy(env, agent_language_guidance(context), language=context.language)
        control = json.loads(args.a0_control.read_bytes()) if args.a0_control else None
        manifest.update(verify_wire(wire,args.penalty,args.reminder,rendered_policy,task.ticket,control))
        manifest["stored_policy_sha256"] = stored_sha
        manifest["rendered_original_policy_sha256"] = hashlib.sha256(rendered_policy.encode()).hexdigest()
        manifest["effective_sampling_log"] = verify_effective(wire,server,args.penalty)
        if not isinstance(record[0].get("seed"),int) or wire["request"].get("seed") != record[0]["seed"]:
            raise ValueError("first request seed differs from tau2's derived trial seed")
        manifest["trial_seed"]=record[0]["seed"]
        manifest["first_request_sha256"]=sha(capture)
        manifest["verified"]=True
    write_json(args.out/"run_manifest.json",manifest)


if __name__=="__main__":
    os.environ["TZ"]="Asia/Shanghai"
    time.tzset()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=["probe","smoke","formal"],required=True)
    parser.add_argument("--group",choices=["A0","A","B"],required=True)
    parser.add_argument("--penalty",type=float,choices=[2,1,0],required=True)
    parser.add_argument("--reminder",action="store_true")
    parser.add_argument("--allow-test",action="store_true")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--server-manifest",type=Path,required=True)
    parser.add_argument("--a0-control",type=Path)
    parser.add_argument("--verified-probe",type=Path)
    parser.add_argument("--smoke-decision",type=Path)
    run(parser.parse_args())

