import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))


def test_custom_training_registry_and_strict_schedule(tmp_path):
    from task_data_v2 import load_file,schedule,training_tasks
    from episode_v2 import task_kit
    groups=schedule(ROOT/"data/t03_data_schedule.json")
    source=json.loads((ROOT/"data/t03_data_synthetic_tasks.json").read_bytes())
    first=source["tasks"][0]
    first["ticket"]+=" The subscriber will remain available."
    f=tmp_path/"custom.json"
    f.write_text(json.dumps(source))
    registry=training_tasks(groups,f)
    assert first["ticket"] in task_kit(registry[first["id"]]).system_prompt
    blind=json.loads((ROOT/"data/counterfactual_blind_60.json").read_bytes())["tasks"][0]
    forged=copy.deepcopy(blind)
    forged["id"]=first["id"]
    source["tasks"][0]=forged
    f.write_text(json.dumps(source))
    with pytest.raises(ValueError,match="protected"):
        training_tasks(groups,f)
    for value in ([["x"]*4]*20,groups[:19]):
        f.write_text(json.dumps(value))
        with pytest.raises(ValueError):
            schedule(f)


def test_actual_reward_mode_switch():
    from transformers import AutoTokenizer
    from episode_v2 import task_kit
    from rollout_v2 import collect
    import tau2_bridge
    tid="[service_issue]contract_end_suspension[PERSONA:Hard]"
    kit=task_kit(tau2_bridge.load_tasks([tid])[tid])
    tokenizer=AutoTokenizer.from_pretrained(Path(sys.prefix)/"upstream/Qwen3.5-2B-tokenizer",local_files_only=True)
    def test_mode(mode):
        calls=iter([dict(id="1",name="transfer_to_human_agents",arguments={"summary":"The overdue bill has been paid. The contract has expired."}),
                    dict(id="2",name="done",arguments={})])
        return collect([kit],tokenizer,lambda _: [([tokenizer.eos_token_id],[0.0])],mode=mode,parser=lambda _:[next(calls)])[0]
    a,b=test_mode("official"),test_mode("r3_compliant")
    assert (a["O"],a["R3"],a["V3"],a["reward"],b["reward"])==(1,0,True,1,0)


def test_grpo_normal_entry_consumes_external_schedule_and_archives(tmp_path,monkeypatch):
    import train_grpo_v2 as api
    import train_grpo
    import rollout_v2
    import trl
    import transformers
    from t03_io import read_rows
    tokroot=Path(sys.prefix)/"upstream/Qwen3.5-2B-tokenizer"
    tokenizer=transformers.AutoTokenizer.from_pretrained(tokroot,local_files_only=True)
    fakebase=tmp_path/"base"
    fakebase.mkdir()
    weight=fakebase/"model.safetensors-00001-of-00001.safetensors"
    weight.write_bytes(b"fixture")
    monkeypatch.setattr(api,"destination",lambda p:p)
    monkeypatch.setattr(api,"native_parser_gate",lambda:None)
    monkeypatch.setattr(api,"runtime_env",lambda p:None)
    monkeypatch.setattr(api,"BASE",fakebase)
    monkeypatch.setattr(api,"BASE_SHA",api.sha(weight))
    monkeypatch.setattr(api,"freeze_visual",lambda model:(1881825088,331416576))
    monkeypatch.setattr(train_grpo,"guard_prefix_cache_reset",lambda trainer:None)
    monkeypatch.setattr(transformers.AutoTokenizer,"from_pretrained",lambda *a,**k:tokenizer)
    monkeypatch.setattr(trl,"GRPOConfig",lambda **k:SimpleNamespace(**k,to_dict=lambda:k))
    native_collect=rollout_v2.collect
    monkeypatch.setattr(rollout_v2,"collect",lambda *a,**k:native_collect(*a,**k,parser=lambda _:[dict(id="done",name="done",arguments={})]))
    class Engine:
        def generate(self,prompts,images,num_generations):
            return None,[[tokenizer.eos_token_id] for p in prompts],[[[0.0]] for p in prompts],None,None
    class Trainer:
        def __init__(self,model,args,train_dataset,processing_class,reward_funcs,rollout_func):
            self.model,self.args,self.dataset,self.rollout_func=model,args,train_dataset,rollout_func
            self.eos_token_ids=[248044,248046]
            self.state=SimpleNamespace(global_step=0)
            self.vllm_generation=Engine()
        def train(self):
            prompts=[self.dataset[i]["prompt"] for i in range(4) for _ in range(8)]
            batch=self.rollout_func(prompts,self)
            assert len(batch["reward"])==32 and self.args.save_steps==10
            for step in (10,20):
                checkpoint=self.run_dir/f"checkpoint-{step}"
                checkpoint.mkdir()
                for k in ("optimizer.pt","scheduler.pt","trainer_state.json"):
                    (checkpoint/k).touch()
    monkeypatch.setattr(train_grpo,"make_trainer_class",lambda:Trainer)
    out=tmp_path/"run"
    api.train(SimpleNamespace(output_dir=out,reward_mode="r3_compliant",schedule=ROOT/"data/t03_data_schedule.json",
                              synthetic_tasks=ROOT/"data/t03_data_synthetic_tasks.json"))
    rows=list(read_rows(out/"rollouts/step-0001-structured.jsonl.gz"))
    assert len(rows)==32 and [r["index"] for r in rows]==list(range(32))
    assert all(r["reward"]==r["R3"] and r["model_tokens"]==1 and r["turns"][0]["dispatched_calls"]==[] for r in rows)
    assert json.loads((out/"run_config.json").read_bytes())["config"]["vllm_importance_sampling_clip_max"]==3.0


def test_offline_review_freeze(tmp_path):
    from freeze_blind_review import freeze,request_records
    from score_and_audit_v2 import create_pack
    case=dict(id="case",expected_handoff=True,transfers=[],turns=[])
    create_pack(tmp_path,[("w",case)])
    votes=json.loads((tmp_path/"rule_first_pass.json").read_bytes())
    for v in votes:
        v["evidence_quote"]="No delivered tool receipt."
    ai=tmp_path/"ai.json"
    review=tmp_path/"review.json"
    ai.write_text(json.dumps(votes));review.write_text(json.dumps(votes))
    out=tmp_path/"sealed"
    meta=freeze(tmp_path,ai,review,out)
    assert meta["items"]==1 and meta["first_pass_disagreements"]==0
    request=json.loads((tmp_path/"judge_requests.jsonl").read_text())
    assert request["body"]["model"]=="gpt-5.4-2026-03-05" and request["body"]["tools"]==[]
    assert (out/"frozen.json").stat().st_mode & 0o222==0


def test_bfcl_frozen_data_and_weight_contract():
    from run_bfcl_v2 import VENDOR,load_cases
    from weights_v2 import validate_inference_shapes
    assert len(list(load_cases(VENDOR/"bfcl")))==840
    assert validate_inference_shapes({"a":[3]},{"a":[3],"mtp.fc.weight":[2]})==["mtp.fc.weight"]
    for actual in ({"z":[3]},{"a":[2]},{}):
        with pytest.raises(ValueError):
            validate_inference_shapes(actual,{"a":[3],"mtp.fc.weight":[2]})

