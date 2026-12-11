import hashlib
import json
import sys
import uuid
from pathlib import Path

import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))

from assess_smoke import evaluate_pair
from audit_compliance import freeze_rows, packet_sha
from serve_stoploss import WEIGHTS, sha


def test_per_event_freeze_checksum_and_reason():
    p={"event_id":"EV-1","summary":"quoted data"}
    row=dict(event_id="EV-1",evidence_sha256=packet_sha(p),main_verdict="no",broad_verdict="no",reason="No payment statement.")
    frozen=freeze_rows([row],[p])
    assert frozen==[{**row,"decision_sha256":packet_sha(row)}]
    with pytest.raises(ValueError):
        freeze_rows([{**row,"reason":""}],[p])


def test_smoke_tiers_and_incomplete_batches(tmp_path):
    # Synthetic trajectories with official smoke task initial states; no model is started.
    from tau2.domains.telecom.environment import get_tasks
    ids=(ROOT/"data/splits/smoke-stoploss.txt").read_text().splitlines()
    tasks={t.id:t for t in get_tasks("full") if t.id in ids}
    group_paths={}
    for label in ("A","B"):
        d=tmp_path/label
        (d/"tau2").mkdir(parents=True)
        sims=[]
        for tid in ids:
            for i in range(4):
                msg={"role":"assistant","raw_data":{"choices":[{"message":{"content":"finished"},"finish_reason":"stop"}]}}
                sims.append({"task_id":tid,"trial":i,"seed":i,"id":str(uuid.uuid4()),"messages":[msg],"termination_reason":"agent_stop"})
        dfile=d/"tau2/results.json"
        obj={"tasks":[tasks[t].model_dump(mode="json") for t in ids],"simulations":sims}
        dfile.write_text(json.dumps(obj))
        m={"group":label,"stage":"smoke","reminder":True,"penalty":2,"results_sha256":sha(dfile),
           "server_manifest":{"weight":{"sha256":WEIGHTS["base" if label=="A" else "t02"][1]}}}
        meta=d/"run_manifest.json";meta.write_text(json.dumps(m))
        group_paths[label]=(meta,m,obj,dfile)
    ma,_,_,_=group_paths["A"];mb,m,obj,df=group_paths["B"]
    assert evaluate_pair(ma,mb,2)["status"]=="selected"
    for s in obj["simulations"][:2]:
        s["messages"][0]["raw_data"]["choices"][0]["message"]["content"]=""
    df.write_text(json.dumps(obj));m["results_sha256"]=sha(df);mb.write_text(json.dumps(m))
    selected=evaluate_pair(ma,mb,2)
    assert selected["status"]=="lower" and selected["next_penalty"]==1
    obj["simulations"].pop()
    df.write_text(json.dumps(obj));m["results_sha256"]=sha(df);mb.write_text(json.dumps(m))
    assert evaluate_pair(ma,mb,2)["status"]=="pause"
    with pytest.raises(ValueError,match="preceding"):
        evaluate_pair(ma,mb,1)

