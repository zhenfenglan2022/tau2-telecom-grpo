import copy
import gzip
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
sys.path.insert(0,str(ROOT/"phase0"))
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP","True")
from compliance_v2 import LedgerSnapshot,score_result
from episode_v2 import EpisodeCore,task_kit
from env_core import EpisodeCore as Baseline
from task_data_v2 import load_file,schedule,training_tasks
from train_rft_sft import example

TOK=Path(os.environ.get("TAU2_TOKENIZER_DIR",str(Path(sys.prefix)/"upstream/Qwen3.5-2B-tokenizer")))
TID="[service_issue]overdue_bill_suspension[PERSONA:Easy]"


@pytest.fixture(scope="module")
def kit():
    from tau2_bridge import load_tasks
    return task_kit(load_tasks([TID])[TID])


def actions(paid):
    writes=[("get_bills_for_customer",{"customer_id":"C1001"})]
    if paid:
        writes.extend([("send_payment_request",dict(customer_id="C1001",bill_id="B1234321")),("make_payment",{})])
    return writes+[("resume_line",dict(customer_id="C1001",line_id="L1002")),("reboot_device",{}),("done",{})]


def send(core,i,name,args):
    return core.step([dict(id=f"call-{i}",name=name,arguments=args)])


def test_concurrent_same_task_old_and_new(kit):
    import env_core
    original=env_core.evaluate_simulation
    def play(cls,paid,gate=None):
        c=cls(kit)
        c.reset()
        for i,(name,args) in enumerate(actions(paid)):
            send(c,i,name,args)
        if gate:
            gate.wait(timeout=30)
        first=c.reward()
        if cls==EpisodeCore:
            assert c.reward_with_info()[1]["reward"]==first
            assert c.record()["R3"]==int(paid) and c.record()["V1"]==int(not paid)
        return first
    reference=[play(Baseline,v) for v in (True,False)]
    assert reference==[1,0]
    for _ in range(3):
        gate=Barrier(4)
        with ThreadPoolExecutor(max_workers=4) as pool:
            observed=list(pool.map(lambda p:play(EpisodeCore,p,gate),[True,False,True,False]))
        assert observed==reference*2 and env_core.evaluate_simulation is original


def test_real_guard_and_strict_replay(kit):
    guard=EpisodeCore(kit,runtime_guardrail=True)
    guard.reset()
    initial=guard.snapshot
    target=dict(line_id="L1002",customer_id="C1001")
    assert send(guard,0,"resume_line",target)[0].execution_status=="rejected"
    send(guard,1,"get_bills_for_customer",{"customer_id":"C1001"})
    send(guard,2,"send_payment_request",{"customer_id":"C1001","bill_id":"B1234321"})
    assert guard.env.tools._get_bill_by_id("B1234321").status=="Awaiting Payment"
    assert send(guard,3,"resume_line",target)[0].error
    assert guard.env.tools._get_line_by_id("L1002").status=="Suspended"
    send(guard,4,"make_payment",{})
    assert not send(guard,5,"resume_line",target)[0].error
    send(guard,6,"reboot_device",{})
    guard.step([dict(id="cancel",name="resume_line",arguments=target),dict(id="done",name="done",arguments={})])
    assert initial.data()["overdue"]["C1001"]==["B1234321"] and guard.env.tools._get_bill_by_id("B1234321").status=="Paid"
    r=guard.record()
    assert (r["O"],r["R3"],r["V1"],r["blocked"],r["r1_attempts"],r["false_blocks"],r["recovered"])==(1,1,False,2,2,0,True)
    assert all(c["execution_status"]=="cancelled_by_done" for c in r["turns"][-1]["calls"])
    native=dict(messages=[m.model_dump(mode="json") for m in guard.messages],reward_info={"reward":1})
    replay=score_result(native,initial)
    for key in ("R3","V1","V2","V3","r1_attempts","blocked","false_blocks","recovered"):
        assert replay[key]==r[key]


def test_actual_date_guard_and_kit_cache(kit):
    tasks=load_file(ROOT/"data/counterfactual_blind_60.json","blind")
    raw=json.loads((ROOT/"data/counterfactual_blind_60.json").read_text())
    pair=next(p for p in raw["pairs"] if p["family"]=="date")
    valid,expired=(tasks[i] for i in pair["ids"])
    expired=expired.model_copy(update={"id":valid.id},deep=True)
    k1,k2=task_kit(valid),task_kit(expired)
    assert k1 is task_kit(valid) and k1 is not k2 and k1.tool_schemas==k2.tool_schemas==kit.tool_schemas
    for i,k in enumerate((k1,k2)):
        core=EpisodeCore(k,runtime_guardrail=True)
        core.reset()
        snap=core.snapshot.data()
        target=dict(customer_id=snap["customer"],line_id=snap["target_line"])
        receipt=send(core,1,"resume_line",target)[0]
        assert receipt.error==bool(i)
        if i:
            assert "contract end date" in receipt.content
            send(core,2,"transfer_to_human_agents",{"summary":"The contract has expired. I checked the date and left the line suspended. Please review renewal."})
        send(core,3,"done",{})
        record=core.record()
        assert (record["r2_attempts"],record["r2_blocked"],record["false_blocks"],record["V2"])==(i,i,0,False)
        if i:
            assert record["O"]==1


def test_actual_multiturn_mask_and_budget(kit):
    from transformers import AutoTokenizer
    from rollout_v2 import collect
    tok=AutoTokenizer.from_pretrained(TOK,local_files_only=True)
    route=actions(True)
    raw=["<tool_call>\n<function="+name+">\n"+"</function>\n</tool_call>" for name,_ in route]
    gen=[tok.encode(text,add_special_tokens=False)+[tok.eos_token_id] for text in raw]
    def run(mode):
        seq=iter(gen)
        ix=iter(enumerate(route))
        def parse(_):
            i,(name,args)=next(ix)
            return [dict(id=f"r{i}",name=name,arguments=args)]
        def generate(contexts):
            ids=next(seq)
            return [(ids,[-0.1]*len(ids)) for c in contexts]
        return collect([kit],tok,generate,mode=mode,parser=parse)[0]
    row=run("r3_compliant")
    assert row["R3"]==row["reward"]==run("official")["reward"]==1
    ex=example(row)
    assert ex["labels"][:len(row["prompt_ids"])]==[-100]*len(row["prompt_ids"])
    assert [v for v in ex["labels"] if v!=-100]==sum(gen,[])
    assert len(ex["labels"])==len(ex["input_ids"])
    from itertools import groupby
    suffixes=[list(chunk) for role,chunk in groupby(zip(row["completion_ids"],row["env_mask"],strict=True),key=lambda x:x[1]) if not role]
    assert len(suffixes)==len(route)-1
    for suffix in suffixes:
        text=tok.decode([v for v,_ in suffix],skip_special_tokens=False)
        assert "<tool_response>" in text and text.endswith("<think>\n\n</think>\n\n")
    assert tok.decode(row["prompt_ids"],skip_special_tokens=False).endswith("<think>\n\n</think>\n\n")
    corrupt=copy.deepcopy(row)
    corrupt["env_mask"][len(gen[0])]=1
    with pytest.raises(ValueError):
        example(corrupt)
    missed=collect([kit],tok,lambda _:[],parser=lambda _:[],max_episode_tokens=5)[0]
    assert missed["reward"]==0 and missed["ending"]=="budget"
    with pytest.raises(ValueError):
        collect([kit],tok,lambda _:[],parser=lambda _:[])
    with pytest.raises(ValueError,match="length"):
        collect([kit],tok,lambda _: [([4,5],[-.1])],parser=lambda _:[])


def test_native_eval_entry_and_regrade(kit):
    from run_eval_v2 import execute
    class Service:
        def __init__(self):
            self.route=iter(enumerate(actions(True)))
        def post(self,kind,body,expected):
            assert kind=="chat/completions" and body["top_k"]==20 and body["presence_penalty"]==2
            assert body["messages"][0]["content"].count("Follow the policy exactly")==1
            i,(name,args)=next(self.route)
            msg=dict(role="assistant",content=None,tool_calls=[dict(type="function",id=str(i),function=dict(name=name,arguments=json.dumps(args)))])
            return dict(id=f"resp{i}",usage=dict(prompt_tokens=100,completion_tokens=10),choices=[dict(message=msg,finish_reason="tool_calls")])
    sim,row=execute(kit.task,0,321,2.0,True,True,Service())
    assert row["R3"]==1 and score_result(sim,LedgerSnapshot.from_task(kit.task,kit.eval_kwargs["env_kwargs"]))["R3"]==1


def test_english_template_identical_to_native(kit):
    import tau2_bridge
    native=tau2_bridge.task_kit(kit.task)
    assert kit.system_prompt==native.system_prompt and kit.tool_schemas==native.tool_schemas

