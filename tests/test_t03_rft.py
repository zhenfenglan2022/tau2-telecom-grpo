import copy
import json
import os
import sys
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from t03_io import BASE_SHA, atomic_rows, freeze_visual, sha
from train_rft_sft import select, verify_checkpoint
from task_data_v2 import schedule
from sample_rft_base import generate_one
from run_bfcl_v2 import score_file,VENDOR

TOK=Path(os.environ.get("TAU2_TOKENIZER_DIR",str(Path(sys.prefix)/"upstream/Qwen3.5-2B-tokenizer")))


def test_full_sampling_budget_balanced_selection(tmp_path):
    source=ROOT/"data/t02_schedule.json"
    groups=schedule(source)
    for step,group in enumerate(groups,1):
        rows=[]
        for j,tid in enumerate(group):
            for i in range(8):
                good=j!=3 and i<=j+4
                rows.append(dict(task_id=tid,step=step,index=j*8+i,trial=i,source_weight_sha256=BASE_SHA,schedule_sha256=sha(source),
                                 O=int(good),V1=False,V2=False,V3=False,R3=int(good),ending="done",env_mask=[1,0,0,1],
                                 completion_ids=[3,77,78,4],prompt_ids=[1,2],generated_token_ids=[[3],[4]],turn_lengths=[1,1]))
        atomic_rows(tmp_path/f"step-{step:04d}-structured.jsonl.gz",rows)
    examples,stats=select(tmp_path,groups)
    assert (stats["total_tasks"],stats["zero_positive_tasks"],stats["selected_trajectories"],stats["effective_assistant_tokens"])==(80,20,240,480)
    assert set(tuple(ex["labels"]) for ex in examples)=={(-100,-100,3,-100,-100,4)}
    assert select(tmp_path,groups)[1]==stats
    (tmp_path/"step-0020-structured.jsonl.gz").unlink()
    with pytest.raises(ValueError,match="20 sample"):
        select(tmp_path,groups)


def test_recorded_rft_endpoint_uses_exact_ids():
    class HTTP:
        def post(self,kind,body,expected):
            assert kind=="completions" and body["prompt"]==[28,29,30]
            assert body["temperature"]==body["top_p"]==1 and body["max_tokens"]==1024
            assert "top_k" not in body and not any("penalty" in k for k in body)
            assert body["return_token_ids"]
            return dict(choices=[dict(token_ids=[4,8],logprobs=dict(token_logprobs=[-.3,-.2]))],usage=dict(prompt_tokens=3,completion_tokens=2))
    assert generate_one(HTTP(),[28,29,30])==([4,8],[-.3,-.2])


def test_hf_checkpoint_after_cpu_optimizer_step(tmp_path):
    import torch
    from transformers import AutoConfig,AutoTokenizer,Qwen3_5ForConditionalGeneration
    config=AutoConfig.from_pretrained(TOK,local_files_only=True)
    config.text_config.update(dict(hidden_size=32,intermediate_size=64,num_attention_heads=2,num_key_value_heads=1,
                              head_dim=16,num_hidden_layers=1,layer_types=["full_attention"],vocab_size=128,eos_token_id=2,
                              rope_parameters={"rope_type":"default","rope_theta":10000.0,"partial_rotary_factor":1.0,"mrope_section":[2,2,2]}))
    config.vision_config.update(dict(depth=1,hidden_size=32,out_hidden_size=32,intermediate_size=64,num_heads=2,num_position_embeddings=16))
    torch.manual_seed(42)
    model=Qwen3_5ForConditionalGeneration(config).cpu()
    tokenizer=AutoTokenizer.from_pretrained(TOK,local_files_only=True)
    base,final=tmp_path/"base",tmp_path/"final"
    model.save_pretrained(base)
    tokenizer.save_pretrained(base)
    trainable,frozen=freeze_visual(model,exact=False)
    assert trainable>0 and frozen>0
    params={k:p for k,p in model.named_parameters() if ".visual." in k}
    frozen_before={k:p.detach().clone() for k,p in params.items()}
    ids=torch.tensor([[1,2,3,4,5,6,7,8]])
    labels=torch.tensor([[-100,-100,3,4,-100,-100,7,8]])
    result=model(input_ids=ids,labels=labels,use_cache=False)
    ce=torch.nn.functional.cross_entropy(result.logits[:,:-1].float().reshape(-1,128),labels[:,1:].reshape(-1),ignore_index=-100)
    torch.testing.assert_close(result.loss,ce)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4)
    result.loss.backward()
    opt.step()
    assert all(torch.equal(frozen_before[k],p) for k,p in params.items())
    model.save_pretrained(final)
    tokenizer.save_pretrained(final)
    check=verify_checkpoint(final,base,production=False)
    assert check["tensor_count"]>0 and check["architecture"]=="Qwen3_5ForConditionalGeneration"
    reload=Qwen3_5ForConditionalGeneration.from_pretrained(final,local_files_only=True)
    for (na,a),(nb,b) in zip(model.named_parameters(),reload.named_parameters(),strict=True):
        assert na==nb
        torch.testing.assert_close(a,b,check_dtype=False,rtol=.005,atol=.001)

