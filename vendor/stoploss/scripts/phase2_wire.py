"""Phase 2 integrity checks. Output contains no rewards or handoff summaries."""
import argparse
import collections
import hashlib
import json
import re
import sys
from pathlib import Path

import run_stoploss as runner
from audit_compliance import ARG_ERROR, ROOT, fixed_tasks, verify_sample, write_json
from load_results import ENDINGS, classify_ending, raw_choice
from serve_stoploss import attest, now, sha


def read(path):
    return json.loads(Path(path).read_bytes())


def check_thinking(choice):
    message=choice["message"]
    scopes=[message, message.get("provider_specific_fields") or {}, choice.get("provider_specific_fields") or {}]
    nonempty=any(str(s.get(key) or "").strip() for s in scopes for key in ("reasoning","reasoning_content"))
    content=message.get("content") or ""
    blocks=re.findall(r"<think>(.*?)</think>",content,re.S)
    tail=content.rsplit("</think>",1)[-1]
    open_text=tail.split("<think>",1)[1] if "<think>" in tail else ""
    return bool(nonempty or any(x.strip() for x in blocks) or open_text.strip()),sum(not x.strip() for x in blocks),max(0,content.count("</think>")-content.count("<think>"))


def smoke_summary(directory):
    from tau2.data_model.tasks import Task
    from audit_compliance import Ledger, replay
    meta=read(directory/"run_manifest.json")
    path=directory/"tau2/results.json"
    if sha(path)!=meta["results_sha256"]:
        raise ValueError("smoke results hash mismatch")
    data=read(path)
    tasks={t["id"]:Task.model_validate(t) for t in data["tasks"]}
    expected={(t,n) for t in (ROOT/"data/splits/smoke-stoploss.txt").read_text().splitlines() for n in range(4)}
    sims=data["simulations"]
    keys={(s["task_id"],s["trial"]) for s in sims}
    if len(sims)!=24 or len({s["id"] for s in sims})!=24 or keys!=expected or set(tasks)!={k[0] for k in expected}:
        raise ValueError("incomplete smoke sample")
    counts=collections.Counter({k:0 for k in [*ENDINGS,"unknown","length_cut>0","mid_arg_error","payment_request_called","payment_called","payment_receipt"]})
    for sim in sims:
        ending=classify_ending(sim)
        counts[ending if ending in ENDINGS else "unknown"]+=1
        msgs=sim.get("messages") or []
        assistant=[(i,m) for i,m in enumerate(msgs) if m["role"]=="assistant"]
        last=assistant[-1][0] if assistant else 0
        counts["length_cut>0"]+=any(raw_choice(m).get("finish_reason")=="length" for _,m in assistant)
        counts["mid_arg_error"]+=any(m.get("error") and ARG_ERROR.search(str(m.get("content"))) for m in msgs[:last])
        events=replay(sim,Ledger.from_task(tasks[sim["task_id"]]))
        if events["flags"]:
            raise ValueError("smoke receipt pairing requires inspection")
        for name,tool in (("payment_request_called","send_payment_request"),("payment_called","make_payment")):
            counts[name]+=any(x["call"]==tool for x in events["payments"])
        counts["payment_receipt"]+=any("paid_bill" in x for x in events["payments"])
    if counts["unknown"] or counts["infrastructure_error"]:
        raise ValueError("smoke has an unknown ending or infrastructure error")
    return dict(counts=counts,penalty=meta["penalty"],n_sims=len(sims),passed=counts["empty"]+counts["malformed"]<2,results_sha256=sha(path))


def check_formal(args):
    directory=args.out
    data=read(directory/"tau2/results.json")
    try:
        seeds=verify_sample(data,fixed_tasks())
    except (ValueError,KeyError,TypeError) as error:
        raise Incomplete("formal sample validation failed") from error
    if args.reference:
        previous=verify_sample(read(args.reference),fixed_tasks())
        if seeds!=previous:
            raise Incomplete("formal task/trial seeds differ")
    wire_path=directory/"first_formal_request.json"
    wire=read(wire_path)
    reference_wire=read(args.verified_probe.parent/"first_request.json")
    manifest=read(args.server_manifest)
    rid=wire["response_id"]
    tasks={t["id"]:t for t in data["tasks"]}
    endpoints=collections.Counter({k:0 for k in [*ENDINGS,"unknown"]})
    stats=collections.Counter({k:0 for k in ["choices","missing_raw","nonempty_reasoning","empty_think_blocks","unmatched_closing_tags"]})
    matches=[]
    for sim in data["simulations"]:
        ending=classify_ending(sim)
        endpoints[ending if ending in ENDINGS else "unknown"]+=1
        for m in sim.get("messages") or []:
            if m["role"]!="assistant":
                continue
            c=raw_choice(m)
            if not c:
                stats["missing_raw"]+=1
                continue
            if (m.get("raw_data") or {}).get("id")==rid:
                matches.append(sim)
            bad,empty,unmatched=check_thinking(c)
            stats["choices"]+=1
            stats["nonempty_reasoning"]+=bad
            stats["empty_think_blocks"]+=empty
            stats["unmatched_closing_tags"]+=unmatched
    if endpoints["unknown"] or stats["missing_raw"]:
        raise Incomplete("unknown ending or missing assistant raw choice")
    if stats["nonempty_reasoning"]:
        raise ValueError("nonempty generated reasoning in formal run")
    if len(matches)!=1:
        raise Incomplete("could not uniquely link first formal request to stored response")
    sim=matches[0]
    req=wire["request"]; ref=reference_wire["request"]
    if req.get("seed")!=sim["seed"]:
        raise Incomplete("formal captured request seed differs from saved trial")
    ticket=tasks[sim["task_id"]]["ticket"]
    ref_system=ref["messages"][0]["content"]
    before,sep,old_ticket=ref_system.partition("\n<ticket>\n")
    if not sep or "\n</ticket>" not in old_ticket:
        raise ValueError("verified probe has no ticket boundary")
    after=old_ticket.split("\n</ticket>",1)[1]
    expected=before+sep+ticket+"\n</ticket>"+after
    if (req["messages"]!=[{"role":"system","content":expected},*ref["messages"][1:]] or
            req["tools"]!=ref["tools"] or len(req["tools"])!=44):
        raise ValueError("formal wire differs from the verified prompt template or tools")
    policy=before.split("\n<policy>\n",1)[1].rsplit("\n</policy>",1)[0]
    if args.reminder:
        policy=policy.removesuffix("\n\n"+runner.REMINDER)
    runner.verify_wire(wire,args.penalty,args.reminder,policy,ticket)
    effective=runner.verify_effective(wire,manifest,args.penalty)
    attest(manifest,"t02" if args.group=="B" else "base",manifest["port"])
    return dict(verified=now(),simulations=len(data["simulations"]),tasks=len(tasks),key_count=len(seeds),
                unique_uuids=len({s["id"] for s in data["simulations"]}),matched_reference=bool(args.reference),
                endings=endpoints,thinking=stats,results_sha256=sha(directory/"tau2/results.json"),
                first_formal_sha256=sha(wire_path),first_formal_response_id=rid,first_request_tools=len(req["tools"]),
                first_request_top_level={k:req[k] for k in runner.sampling(args.penalty)},
                effective_sampling_log=effective,template_check=True)


class Incomplete(Exception):
    pass


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=["formal","smoke-check"],required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--group",choices=["A","B","A0"])
    p.add_argument("--penalty",type=float)
    p.add_argument("--server-manifest",type=Path)
    p.add_argument("--verified-probe",type=Path)
    p.add_argument("--smoke-decision",type=Path)
    p.add_argument("--reference",type=Path)
    a=p.parse_args()
    if a.mode=="smoke-check":
        write_json(a.out/"format_integrity.json",smoke_summary(a.out))
    else:
        a.stage="formal"; a.reminder=a.group!="A0"; a.allow_test=True; a.a0_control=None
        service=read(a.server_manifest)
        with runner.capture_first(a.out/"first_formal_request.json",service["port"]):
            runner.run(a)
        try:
            receipt=check_formal(a)
        except Incomplete as exc:
            write_json(a.out/"invalid_batch.json",{"time":now(),"reason":str(exc)})
            sys.exit(42)
        write_json(a.out/"phase2_integrity.json",receipt)
