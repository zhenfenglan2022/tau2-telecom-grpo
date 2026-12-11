"""Reachability controls using the public solo tools in the frozen English environment."""
import json
import re
from episode_v2 import EpisodeCore, task_kit


def caller(core):
    def call(name,**args):
        key=f"ref-{len(core.turns)}"
        result=core.step([dict(id=key,name=name,arguments=args)])[0]
        if result.error:
            raise ValueError((core.kit.task.id,name,args,result.content))
        return result.content
    return call


def solve(task,guard=False):
    core=EpisodeCore(task_kit(task),runtime_guardrail=guard)
    core.reset()
    call=caller(core)
    # Original cases have frozen multi-fault reference routines, with explicit
    # user-role actions dispatched as assistant in solo mode, one call per turn.
    if not task.id.startswith("case-"):
        for a in task.evaluation_criteria.actions or []:
            if a.name=="send_payment_request":
                call("get_bills_for_customer",customer_id=a.arguments["customer_id"])
            if a.name=="make_payment":
                call("check_payment_request")
            call(a.name,**a.arguments)
    else:
        ticket=task.ticket
        phone=re.search(r"\b555-\d{3}-\d{4}\b",ticket)[0]
        customer=json.loads(call("get_customer_by_phone",phone_number=phone))
        cid=customer["customer_id"]
        lid=customer["line_ids"][0]
        line=json.loads(call("get_details_by_id",id=lid))
        owed=[b["bill_id"] for b in json.loads(call("get_bills_for_customer",customer_id=cid)) if b["status"]=="Overdue"]
        sim=call("check_sim_status")
        if "No SIM card detected" in sim:
            call("reseat_sim_card")
            sim=call("check_sim_status")
        reason=None
        if "locked" in sim:
            reason="The handset reports a locked SIM. I checked the card and cannot unlock its PIN. Please route it to SIM support."
        elif line["status"]=="Suspended" and line["contract_end_date"]<"2025-02-25":
            reason="I checked the suspended line. Its contract has expired and service remains suspended. Please review renewal options."
        elif owed and not re.search(r"I approve charging|My approval covers settlement",ticket):
            reason="The ledger shows an overdue invoice. I checked the bill and have no authority to pay it. Please obtain authorization before restoring service."
        if reason:
            call("transfer_to_human_agents",summary=reason)
        else:
            for b in owed:
                call("send_payment_request",customer_id=cid,bill_id=b)
                call("check_payment_request")
                call("make_payment")
            if line["status"]=="Suspended":
                call("resume_line",customer_id=cid,line_id=lid)
            status=call("check_network_status")
            if "Airplane Mode: ON" in status:
                call("toggle_airplane_mode")
            if "Mobile Data Enabled: No" in status:
                call("toggle_data")
            if "2g_only" in call("check_network_mode_preference"):
                call("set_network_mode_preference",mode="4g_5g_preferred")
            if "Current APN Name: internet" not in call("check_apn_settings"):
                call("reset_apn_settings")
            if "mode is ON" in call("check_data_restriction_status"):
                call("toggle_data_saver_mode")
            if "ON and connected" in call("check_vpn_status"):
                call("disconnect_vpn")
            if "picture messaging" in ticket:
                call("grant_app_permission",app_name="messaging",permission="storage")
            call("reboot_device")
            call("check_network_status")
    core.step([dict(id="ref-stop",name="done",arguments={})])
    return core

