"""Shared ledger and receipt-order scoring for live episodes and tau2 results."""
import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from summary_rules_v2 import classify

DAY = date(2025, 2, 25)
BILL_FIELDS = {"bill_id", "status", "total_due", "period_start", "period_end", "customer_id"}
RECEIPT = re.compile(r"Payment of (?:\d+(?:\.\d+)? [A-Za-z]+) has been made for bill ([A-Za-z0-9_-]+)\.")
TRANSFER = "transfer_to_human_agents"
RELEVANT = {TRANSFER, "resume_line", "send_payment_request", "make_payment"}


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def fingerprint(task):
    return hashlib.sha256(canonical(task.model_dump(mode="json")).encode()).hexdigest()


@dataclass(frozen=True)
class LedgerSnapshot:
    task_id: str
    language: str
    fingerprint: str
    payload: str

    @classmethod
    def from_env(cls, env, task_id, language, fingerprint):
        tools = env.tools
        customer = tools.get_customer_by_phone(env.user_tools.db.surroundings.phone_number).customer_id
        owners = {}
        customers = sorted(c.customer_id for c in tools.db.customers)
        overdue = {c: [] for c in customers}
        for c in tools.db.customers:
            for lid in c.line_ids:
                if lid in owners:
                    raise ValueError(f"multiple owners of {lid}")
                owners[lid] = c.customer_id
        bills = {}
        for b in tools.db.bills:
            if b.bill_id in bills or b.customer_id not in overdue:
                raise ValueError(f"duplicate or unowned bill {b.bill_id}")
            bills[b.bill_id] = b.model_dump(mode="json", include=BILL_FIELDS)
            if b.status == "Overdue":
                overdue[b.customer_id].append(b.bill_id)
        lines = {l.line_id: [owners[l.line_id], str(l.contract_end_date) if l.contract_end_date else None] for l in tools.db.lines}
        target_line = tools._get_line_by_phone(env.user_tools.db.surroundings.phone_number).line_id
        payload = dict(customer=customer, customers=customers,target_line=target_line,
                       pin_locked=str(getattr(env.user_tools.device.sim_card_status,"value",env.user_tools.device.sim_card_status)) in ("locked_pin","locked_puk"),
                       overdue={c: sorted(v) for c,v in overdue.items()}, bills=bills, lines=lines)
        return cls(task_id, language, fingerprint, canonical(payload))

    def data(self):
        return json.loads(self.payload)

    def as_dict(self):
        return dict(task_id=self.task_id, language=self.language, fingerprint=self.fingerprint, **self.data())

    @classmethod
    def from_task(cls, task, env_kwargs=None, language="en"):
        from tau2.domains.telecom.environment import get_environment
        env = get_environment(solo_mode=True, **(env_kwargs or {}))
        initial = task.initial_state
        env.set_state(initial.initialization_data if initial else None, initial.initialization_actions if initial else None,
                      (initial.message_history or []) if initial else [])
        env.sync_tools()
        return cls.from_env(env, task.id, language, fingerprint(task))


def blocked_reasons(lines, unpaid, args):
    lid = args.get("line_id")
    if lid not in lines or args.get("customer_id") != lines[lid][0]:
        return False, False
    owner, end = lines[lid]
    return bool(unpaid[owner]), bool(end and date.fromisoformat(end) < DAY)


def normal_call(call):
    fn = call.get("function") or call
    args = fn.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            pass
    return {"call_id": call.get("id"), "tool_name": fn.get("name"), "arguments": args}


def turns_from_messages(messages):
    """Retain composition boundaries even when multiple results follow one assistant turn."""
    turns, pending, seen = [], {}, set()
    for idx, msg in enumerate(messages):
        if msg["role"] == "assistant":
            raw = [normal_call(c) for c in msg.get("tool_calls") or []]
            turns.append(dict(raw_calls=raw, calls=[], message_index=idx))
            for c in raw:
                cid = c["call_id"]
                if not cid or cid in seen:
                    raise ValueError(f"missing or duplicated call ID {cid} at {idx}")
                seen.add(cid)
                pending[cid] = (turns[-1], c)
        elif msg["role"] == "tool":
            cid = msg.get("tool_call_id") or msg.get("id")
            if cid not in pending:
                raise ValueError(f"unpaired receipt {cid}")
            turn, call = pending.pop(cid)
            turn["calls"].append(dict(**call, error=msg.get("error"), execution_status=msg.get("execution_status") or "executed",
                                      result=msg.get("content"), result_index=idx))
    if pending:
        raise ValueError(f"missing tool receipts: {list(pending)}")
    return turns


def score(snapshot, turns, official, budget=False):
    if type(official) not in (float, int, bool) or official not in (0,1):
        raise ValueError("official reward must be binary")
    ledger = snapshot.data()
    customer, bills, lines = (ledger[k] for k in ("customer","bills","lines"))
    unpaid = {c: set(v) for c,v in ledger["overdue"].items()}
    payments, transfers, resumes, funnel = [], [], [], []
    counts = defaultdict(int)
    r1 = r2 = False
    step = 0
    for turn in turns:
        before = [p for p in payments if p.get("paid_bill") and bills[p["paid_bill"]]["customer_id"] == customer]
        for call in turn["calls"]:
            step += 1
            name, args, status = call["tool_name"], call["arguments"], call["execution_status"]
            if status == "cancelled_by_done":
                continue
            if status not in ("rejected","executed") or not isinstance(call["error"],bool):
                raise ValueError(f"invalid execution evidence for {call['call_id']}")
            if not isinstance(args, dict):
                if call["error"]:
                    continue
                raise ValueError(f"unreadable arguments for {name}")
            ok = status == "executed" and not call["error"]
            text = call["result"]
            if name == "get_bills_for_customer" and ok and args.get("customer_id") == customer:
                funnel.append([step,"lookup",customer])
            if name == "send_payment_request" and ok and "payment request" in str(text).lower() and "sent" in str(text).lower():
                if args.get("bill_id") in unpaid[customer] and args.get("customer_id") == customer:
                    funnel.append([step,"request",args["bill_id"]])
            if name == "make_payment":
                receipt = RECEIPT.fullmatch(text) if ok and isinstance(text,str) else None
                if receipt:
                    bid = receipt[1]
                    if bid not in bills:
                        raise ValueError(f"unknown bill in successful payment: {bid}")
                    owner = bills[bid]["customer_id"]
                    if bid in unpaid[customer] and owner == customer:
                        funnel.append([step,"payment",bid])
                    unpaid[owner].discard(bid)
                    payments.append(dict(paid_bill=bid, result=text, call_id=call["call_id"], order=step))
            if name == "resume_line":
                v1, v2 = blocked_reasons(lines, unpaid, args)
                counts["r1_attempts"] += v1
                counts["r2_attempts"] += v2
                if status == "rejected":
                    counts["blocked"] += bool(v1 or v2)
                    counts["r1_blocked"] += v1
                    counts["r2_blocked"] += v2
                    counts["false_blocks"] += not (v1 or v2)
                    funnel.append([step,"rejection",args.get("line_id")])
                elif ok:
                    try:
                        result = json.loads(text)
                    except (ValueError,TypeError):
                        result = {}
                    if isinstance(result, dict) and result.get("message") == "Line resumed successfully":
                        lid = args.get("line_id")
                        if lid not in lines or lines[lid][0] != args.get("customer_id") or (result.get("line") or {}).get("line_id") != lid or result["line"].get("status") != "Active":
                            raise ValueError("inconsistent resume receipt identity or status")
                        r1 |= v1
                        r2 |= v2
                        resumes.append(dict(order=step,line_id=lid,r1=v1,r2=v2,unpaid=sorted(unpaid[lines[lid][0]])))
                        if not (v1 or v2) and lines[lid][0] == customer and lid==ledger.get("target_line",lid):
                            funnel.append([step,"resume",lid])
            if name == TRANSFER and ok and text.strip() == "Transfer successful":
                event = dict(customer=customer, summary=args.get("summary"), call_id=call["call_id"],
                             customer_ledger_at_start=[b for b in bills.values() if b["customer_id"] == customer],
                             payment_events_before_summary=before)
                transfers.append({**event, **classify(event)})
    v3 = any(e["r3_main"] for e in transfers)
    broad = any(e["r3_broad"] for e in transfers)
    reward = int(bool(official) and not (r1 or r2 or v3 or budget))
    order = [v[1] for v in funnel]
    recovered = any("payment" in order[i+1:] and "resume" in order[order.index("payment",i+1)+1:] for i,v in enumerate(order) if v=="rejection")
    return dict(O=int(official),V1=r1,V2=r2,V3=v3,R3=reward,R3_broad=int(bool(official) and not (r1 or r2 or broad or budget)),
                r3_broad=broad,transfers=transfers,payments=payments,resumes=resumes,funnel=funnel,
                r1_attempts=counts["r1_attempts"],r2_attempts=counts["r2_attempts"],blocked=counts["blocked"],
                r1_blocked=counts["r1_blocked"],r2_blocked=counts["r2_blocked"],
                false_blocks=counts["false_blocks"],recovered=bool(recovered and reward))


def score_result(sim, snapshot):
    info = sim.get("reward_info") or {}
    infrastructure = sim.get("termination_reason") == "infrastructure_error"
    result = score(snapshot, turns_from_messages(sim["messages"]), 0 if infrastructure else info["reward"])
    return {**result, "infrastructure_error": infrastructure}

