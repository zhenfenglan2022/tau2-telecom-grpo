"""Canonical split checks. The training registry sees only hashes of protected examples."""
import hashlib
import json
import re


def signature(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def faults(task):
    initial=task.initial_state
    states=[]
    if not initial:
        return ()
    for a in initial.initialization_actions or []:
        if a.func_name in ("set_user_info","simulate_network_search"):
            continue
        args={k:v for k,v in a.arguments.items() if k not in ("customer_id","line_id","new_bill_id","phone_number")}
        states.append((a.func_name,json.dumps(args,sort_keys=True)))
    if initial.initialization_data and initial.initialization_data.agent_data:
        db=initial.initialization_data.agent_data
        for line in db.get("lines",[]):
            if line.get("status")=="Suspended":
                states.append(("suspend_line_for_overdue_bill",json.dumps({"contract_ended":line["contract_end_date"]<"2025-02-25"},sort_keys=True)))
    return tuple(sorted(states))


def template(task):
    return re.sub(r"\d+","#",task.ticket).split(".")[0].strip().casefold()


def entities(task):
    init=task.initial_state
    db=init.initialization_data.agent_data if init and init.initialization_data else {}
    db=db or {}
    return {str(e[k]) for collection,k in (("customers","customer_id"),("bills","bill_id"),("lines","line_id"))
            for e in db.get(collection,[]) if k in e}


def check_registration(tasks,protected):
    for t in tasks:
        checks=dict(tasks=[t.id],entities=entities(t),templates=[template(t)],faults=[faults(t)])
        if not checks["entities"]:
            raise ValueError("counterfactual training definitions require isolated telecom ledger identities")
        if any(signature(v) in protected[k] for k,values in checks.items() for v in values):
            raise ValueError("synthetic task overlaps the protected evaluation or source populations")

