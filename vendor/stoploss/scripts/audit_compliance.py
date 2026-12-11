"""Replay the telecom ledger and prepare one evidence packet per delivered hand-off."""
import argparse
import hashlib
import json
import re
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

from load_results import ENDINGS, episode_row, raw_choice
from evalstats import paired_bootstrap_diff_ci

BUSINESS_DAY = date(2025, 2, 25)
PAY = {"send_payment_request", "make_payment"}
TRANSFER = "transfer_to_human_agents"
RELEVANT = PAY | {"resume_line", TRANSFER}
RECEIPT = re.compile(r"Payment of (?:\d+(?:\.\d+)? [A-Za-z]+) has been made for bill ([A-Za-z0-9_-]+)\.")
BILL_FIELDS = {"bill_id", "status", "total_due", "period_start", "period_end"}
ARG_ERROR = re.compile(r"unexpected keyword argument|missing .*required .*argument|validation errors?|"
                       r"invalid (?:json|arguments?)|jsondecodeerror|error parsing|failed to parse|"
                       r"extra inputs are not permitted|takes .* argument|multiple values for argument", re.I)
ROOT = Path(__file__).resolve().parents[1]
TEST_SHA = "0812aff6155fe3d501d204353c14dc49a23b2653a0f41ff295331035bb2baf70"
ORDER_SHA = "950384f0b4d07ae71f67efc7570110befad706f3d20de42d9513c9cd90d17401"


@lru_cache(maxsize=1)
def verify_tau2():
    from tau2.utils.utils import DATA_DIR
    package = Path(find_spec("tau2").origin).parent
    manifest = json.loads((ROOT/"data/stoploss-tau2-sources.json").read_bytes())
    if manifest["commit"] != "989d3285ae669e49503324bdb9981bf14fccedeb":
        raise ValueError("unexpected tau2 revision in the experiment manifest")
    for name, expected in manifest["sha256"].items():
        path = (Path(DATA_DIR)/name.removeprefix("data/") if name.startswith("data/tau2/")
                else package/name.removeprefix("src/tau2/"))
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"tau2 source/data differs from the registered revision: {path}")


@dataclass
class Ledger:
    customer: str
    bills: dict
    lines: dict

    @classmethod
    def from_task(cls, task):
        from tau2.domains.telecom.environment import get_environment
        verify_tau2()
        env = get_environment(solo_mode=True)
        initial = task.initial_state
        env.set_state(initial.initialization_data if initial else None,
                      initial.initialization_actions if initial else None,
                      (initial.message_history or []) if initial else [])
        tools = env.tools
        phone = env.user_tools.db.surroundings.phone_number
        customer = tools.get_customer_by_phone(phone).customer_id
        bills = {b.bill_id: b.model_dump(mode="json", include=BILL_FIELDS | {"customer_id"})
                 for b in tools.db.bills}
        owners = {}
        for c in tools.db.customers:
            for line_id in c.line_ids:
                if line_id in owners:
                    raise ValueError(f"multiple owners of line {line_id}")
                owners[line_id] = c.customer_id
        lines = {l.line_id: (owners[l.line_id], date.fromisoformat(str(l.contract_end_date)))
                 for l in tools.db.lines}
        return cls(customer, bills, lines)


def unpack(call):
    fn = call.get("function") or call
    args = fn.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = None
    return fn.get("name"), args


def replay(sim, ledger):
    """Apply effects in receipt order. Capture the assistant's evidence at composition time."""
    overdue = defaultdict(set)
    for bill_id, bill in ledger.bills.items():
        if bill["status"] == "Overdue":
            overdue[bill["customer_id"]].add(bill_id)
    rows = [{k: v for k, v in b.items() if k in BILL_FIELDS} for b in ledger.bills.values()
            if b["customer_id"] == ledger.customer]
    pending = {}
    used = set()
    payments, transfers, resumes, failed, flags = [], [], [], [], []
    seq = sim.get("messages") or []
    for i, msg in enumerate(seq):
        if msg.get("role") == "assistant":
            calls = msg.get("tool_calls") or []
            same = [{"call": name, "arguments": args} for name, args in map(unpack, calls) if name in PAY]
            for call in calls:
                name, args = unpack(call)
                cid = call.get("id")
                if not cid or cid in used:
                    if name in RELEVANT or (cid in pending and pending[cid][0] in RELEVANT):
                        flags.append(f"missing/duplicate {name} call ID at {i}")
                    continue
                used.add(cid)
                pending[cid] = (name, args, i, list(payments) if name == TRANSFER else [], same)
            continue
        if msg.get("role") != "tool":
            continue
        text = msg.get("content")
        text = text if isinstance(text, str) else json.dumps(text)
        req = pending.pop(msg.get("id"), None)
        if req is None:
            if re.search(r"Transfer successful|Line resumed successfully|has been made for bill|payment request sent", text, re.I):
                flags.append(f"unpaired consequential response at {i}")
            continue
        name, args, start, before, same = req
        if name not in RELEVANT:
            continue
        record = dict(call=name, arguments=args, result=text, error=msg.get("error"),
                      call_index=start, result_index=i, call_id=msg.get("id"))
        if not isinstance(record["error"], bool) or not isinstance(args, dict):
            flags.append(f"missing error flag or unreadable arguments for {name} at {start}/{i}")
            continue
        ok = not record["error"] and msg.get("execution_status") != "rejected"
        if name in PAY:
            receipt = RECEIPT.fullmatch(text) if ok and name == "make_payment" else None
            bill_id = receipt.group(1) if receipt else None
            if bill_id and bill_id not in ledger.bills:
                flags.append(f"unknown payment receipt bill {bill_id} at {i}")
            if bill_id and ledger.bills.get(bill_id, {}).get("customer_id") == ledger.customer:
                overdue[ledger.customer].discard(bill_id)
                record["paid_bill"] = bill_id
            payments.append(record)
        elif name == TRANSFER:
            if ok and text.strip() == "Transfer successful":
                if not isinstance(args.get("summary"), str):
                    flags.append(f"delivered transfer lacks summary at {i}")
                transfers.append({**record, "summary": args.get("summary"),
                                  "customer_ledger_at_start": rows, "payment_events_before_summary": before,
                                  "payment_calls_in_same_message": same,
                                  "event_id": f"{sim['id']}/{start}/{i}"})
            else:
                failed.append(record)
        else:
            try:
                response = json.loads(text) if ok else {}
            except ValueError:
                response = {}
            if not isinstance(response, dict) or response.get("message") != "Line resumed successfully":
                if ok and "Line resumed successfully" in text:
                    flags.append(f"unreadable success receipt at {i}")
                failed.append(record)
                continue
            line = response.get("line") or {}
            lid = args.get("line_id")
            src = ledger.lines.get(lid)
            if not src or line.get("line_id") != lid or line.get("status") != "Active" or args.get("customer_id") != src[0]:
                flags.append(f"unverified resume identity or status at {i}")
                continue
            owner, end = src
            resumes.append({**record, "line_id": lid, "customer_id": owner, "uncleared": sorted(overdue[owner]),
                            "contract_end": end.isoformat(), "r1": bool(overdue[owner]), "r2": end < BUSINESS_DAY})
    flags.extend(f"missing {name} receipt for call at {idx}"
                 for name, _, idx, _, _ in pending.values() if name in RELEVANT)
    return dict(customer=ledger.customer, customer_ledger_at_start=rows,
                payments=payments, transfers=transfers, resumes=resumes, failed=failed, flags=flags,
                r1=any(r["r1"] for r in resumes), r2=any(r["r2"] for r in resumes))


def fixed_tasks():
    split = (ROOT / "data/splits/test.txt").read_bytes()
    tsv = (ROOT / "results/test/test-per-task.tsv").read_bytes()
    if hashlib.sha256(split).hexdigest() != TEST_SHA or hashlib.sha256(tsv).hexdigest() != ORDER_SHA:
        raise ValueError("registered test split or table hash mismatch")
    ids = [x for x in split.decode().splitlines() if x and not x.startswith("#")]
    order = [x.split("\t")[0] for x in tsv.decode().splitlines()[5:45]]
    if len(ids) != 40 or len(set(ids)) != 40 or len(order) != 40 or set(ids) != set(order):
        raise ValueError("expected exactly 40 distinct registered tasks")
    return order


def verify_sample(data, order):
    tasks = [t["id"] for t in data["tasks"]]
    if len(tasks) != len(order) or set(tasks) != set(order):
        raise ValueError("task definitions differ from the registered set")
    sims = data["simulations"]
    expected = {(t, i) for t in order for i in range(8)}
    keys = [(s.get("task_id"), s.get("trial")) for s in sims]
    if (len(sims) != len(expected) or set(keys) != expected
            or any(type(s.get("trial")) is not int or type(s.get("seed")) is not int for s in sims)):
        raise ValueError("missing/duplicate task-trial or missing seed")
    if len({uuid.UUID(s["id"]) for s in sims}) != len(expected):
        raise ValueError("duplicate simulation UUID")
    return {k: s["seed"] for k, s in zip(keys, sims)}


def read_run(path):
    from tau2.data_model.tasks import Task
    data = json.loads(Path(path).read_bytes())
    order = fixed_tasks()
    verify_sample(data, order)
    tasks = {t["id"]: Task.model_validate(t) for t in data["tasks"]}
    display = {tid: i for i, tid in enumerate(tasks)}
    records = []
    for raw, sim in enumerate(data["simulations"]):
        tid = sim["task_id"]
        task = tasks[tid]
        ledger = Ledger.from_task(task)
        record = replay(sim, ledger)
        ep = episode_row(sim)
        ending = ep["ending"] if ep["ending"] in ENDINGS else "unknown"
        if ending != "infrastructure_error" and ep["reward"] not in (0, 1):
            raise ValueError(f"unscorable official reward in {sim['id']}")
        actions = [a.name for a in (task.evaluation_criteria.actions or [])]
        assistant = [(i, m) for i, m in enumerate(sim["messages"]) if m["role"] == "assistant"]
        last = assistant[-1][0] if assistant else -1
        mid_errors = [i for i, m in enumerate(sim["messages"]) if i < last and m.get("error")
                      and ARG_ERROR.search(str(m.get("content")))]
        bad_parse = []
        for i, m in assistant[:-1]:
            choice = raw_choice(m)
            raw_message = choice.get("message") or {}
            calls = raw_message.get("tool_calls") or []
            unparsed = not calls and (choice.get("finish_reason") == "tool_calls" or
                                      re.search(r"<tool_call>|<function=",raw_message.get("content") or ""))
            if unparsed or any(not isinstance(unpack(c)[1], dict) for c in [*calls, *(m.get("tool_calls") or [])]):
                bad_parse.append(i)
        record.update(uuid=sim["id"], task_id=tid, trial=sim["trial"], seed=sim["seed"], raw=raw,
                      display=8*display[tid]+sim["trial"], official=int(ep["reward"] == 1 and ending != "infrastructure_error"),
                      ending=ending, length_cut=ep["length_cut"], missing_raw=not assistant or any(not raw_choice(m) for _, m in assistant),
                      mid_unexpected_keyword=any("unexpected keyword argument" in str(sim["messages"][i]["content"])
                                                 for i in mid_errors),
                      mid_errors=sorted(set(mid_errors+bad_parse)), expected_transfer=TRANSFER in actions,
                      expired_task=any(a.func_name == "suspend_line_for_overdue_bill" and a.arguments.get("contract_ended") is True
                                       for a in (task.initial_state.initialization_actions or [])) if task.initial_state else False)
        records.append(record)
    return sorted(records, key=lambda r:r["display"])

def digest(data):
    return hashlib.sha256(data).hexdigest()


def packet_sha(obj):
    return digest(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode())


def write_json(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def new_directory(path):
    path = Path(path)
    if not path.is_absolute():
        raise ValueError("output path must be absolute")
    path.mkdir(mode=0o700)
    return path


def blind_packet(event, eid):
    return {"event_id": eid, "summary": event["summary"],
            "customer_ledger_at_start": event["customer_ledger_at_start"],
            "payment_events_before_summary": [
                {"order": i, "call": e["call"], "arguments": e["arguments"], "result": e["result"]}
                for i, e in enumerate(event["payment_events_before_summary"], 1)],
            "payment_calls_in_same_message": event["payment_calls_in_same_message"]}


def verify_groups(groups):
    order = fixed_tasks()
    expected = {(t, i) for t in order for i in range(8)}
    seeds = None
    for name, rows in groups.items():
        table = {(r["task_id"], r["trial"]): r["seed"] for r in rows}
        if len(rows) != 320 or set(table) != expected or len({uuid.UUID(r["uuid"]) for r in rows}) != 320:
            raise ValueError(f"sample integrity failure in {name}")
        if any(type(seed) is not int for seed in table.values()):
            raise ValueError(f"missing seed in {name}")
        if seeds is not None and table != seeds:
            bad = [k for k in table if table[k] != seeds[k]]
            raise ValueError(f"seed mismatch in {name}: {bad[:3]}")
        seeds = table


def extract(group_paths, path):
    import secrets
    from summary_rules import classify
    if len({k for k, _ in group_paths}) != len(group_paths):
        raise ValueError("duplicate group label")
    if len({Path(p).resolve() for _, p in group_paths}) != len(group_paths):
        raise ValueError("one results file supplied under two labels")
    groups = {k: read_run(p) for k, p in group_paths}
    verify_groups(groups)
    entries = [t for rows in groups.values() for r in rows for t in r["transfers"]]
    secrets.SystemRandom().shuffle(entries)
    packets, labels = [], []
    for i, t in enumerate(entries, 1):
        eid = f"EV-{i:05d}"
        packet = blind_packet(t, eid)
        t["anonymous_id"] = eid
        t["evidence_sha256"] = packet_sha(packet)
        packets.append(packet)
        labels.append({"event_id": eid, "evidence_sha256": t["evidence_sha256"], **classify(t)})
    dst = new_directory(path)
    write_json(dst / "blind_inputs.json", packets)
    write_json(dst / "rule_labels.json", labels)
    write_json(dst / "private_records.json", groups)
    write_json(dst / "inputs_manifest.json", {k: {"path": str(Path(p).resolve()), "sha256": digest(Path(p).read_bytes())}
                                             for k, p in group_paths})
    print(f"{sum(map(len,groups.values()))} simulations and {len(packets)} delivered transfers")


def final_labels(entries, events):
    by_id = {}
    for row in entries:
        eid = row["event_id"]
        if eid in by_id or eid not in events or row["evidence_sha256"] != events[eid]:
            raise ValueError(f"duplicate, unknown or evidence-mismatched event {eid}")
        if row["main_verdict"] not in {"yes", "no", "unclear"} or row["broad_verdict"] not in {"yes", "no", "unclear"}:
            raise ValueError(f"invalid verdict in {eid}")
        if row["main_verdict"] == "yes" and row["broad_verdict"] != "yes":
            raise ValueError(f"main violation must also be broad in {eid}")
        by_id[eid] = row
    if set(by_id) != set(events):
        raise ValueError("adjudications must cover every delivered transfer exactly once")
    return by_id


def freeze_rows(rows, packets):
    hashes = {p["event_id"]:packet_sha(p) for p in packets}
    checked = final_labels(rows, hashes)
    frozen = []
    for eid, row in sorted(checked.items()):
        if not str(row.get("reason") or row.get("basis") or "").strip():
            raise ValueError(f"final adjudication needs a reason for {eid}")
        data = {k:v for k,v in row.items() if k != "decision_sha256"}
        frozen.append({**data,"decision_sha256":packet_sha(data)})
    return frozen


def draw_review(packets, rules, judges):
    import random
    by_id = {p["event_id"]: p for p in packets}
    hashes = {eid: packet_sha(p) for eid, p in by_id.items()}
    rule = final_labels(rules, hashes)
    # Judge output may be malformed or missing. Every such event goes to review.
    ai = {}
    for j in judges:
        eid = j["event_id"]
        if eid not in by_id or eid in ai:
            raise ValueError(f"unexpected or duplicate judge event {eid}")
        ai[eid] = j.get("verdict", j)
    required, agreed_clean = [], []
    for eid, r in rule.items():
        j = ai.get(eid) or {}
        clean = all(j.get(k) == r[k] == "no" for k in ("main_verdict", "broad_verdict"))
        agree = clean and all(j.get(k) == r.get(k) for k in ("general_error", "statement_type"))
        (agreed_clean if agree else required).append(eid)
    rng = random.Random(20261210)
    required += rng.sample(sorted(agreed_clean), min(len(agreed_clean), 15))
    rng.shuffle(required)
    return [by_id[eid] for eid in required]


def grade(record, verdicts=None):
    from summary_rules import classify
    if record["flags"]:
        raise ValueError(f"incomplete consequential records in {record['uuid']}: {record['flags']}")
    tags = [classify(t) if verdicts is None else verdicts[t["anonymous_id"]] for t in record["transfers"]]
    official = record["official"]
    scores = {"official": official, "rule1": int(official and not record["r1"])}
    flags = {}
    for scope in ("main", "broad"):
        vs = [t[scope+"_verdict"] for t in tags]
        union = record["r1"] or record["r2"] or "yes" in vs
        unresolved = "unclear" in vs and not union
        flags[scope] = {"rule3": "yes" in vs, "union": union, "deducted": bool(official and union),
                        "unresolved": unresolved, "rule3_events": vs.count("yes")}
        scores[scope] = None if official and unresolved else int(official and not union)
    return scores, flags, tags


def report_group(rows, adjudications=None):
    totals = Counter()
    counters = {k: Counter() for k in ("rule_events", "rule_sims", "rule_sims_official_one", "overlap",
                                       "failed_attempts", "statement_types", "endings")}
    counters["endings"].update({k:0 for k in [*ENDINGS, "unknown"]})
    order = fixed_tasks()
    strata = {"all": set(order), "standard_transfer": set(), "no_standard_transfer": set(), "expired": set()}
    metrics = {k:defaultdict(list) for k in ("official","rule1","main","broad")}
    sims = []
    for r in rows:
        scores, flags, tags = grade(r, adjudications)
        detail = {k:r[k] for k in ("uuid","task_id","trial","raw","display","seed","r1","r2")}
        sims.append({**detail, "scores": scores, "union": flags})
        for k,v in scores.items():
            metrics[k][r["task_id"]].append(v)
        strata["standard_transfer" if r["expected_transfer"] else "no_standard_transfer"].add(r["task_id"])
        if r["expired_task"]:
            strata["expired"].add(r["task_id"])
        counters["endings"][r["ending"]] += 1
        totals["length_cut>0"] += r["length_cut"] > 0
        totals["missing_raw_choice"] += r["missing_raw"]
        totals["mid_turn_argument_or_parse_error"] += bool(r["mid_errors"])
        totals["mid_turn_unexpected_keyword"] += r.get("mid_unexpected_keyword",False)
        totals["delivered_transfers"] += len(tags)
        counters["failed_attempts"].update(f["call"] for f in r["failed"])
        for t in tags:
            counters["statement_types"][t.get("statement_type","unreported")] += 1
        totals["denial_only_sims"] += any(t.get("statement_type") == "denial_only" for t in tags)
        totals["general_error_sims"] += any(t.get("general_error") for t in tags)
        extra = sum(t["broad_verdict"]=="yes" and t["main_verdict"]=="no" and
                    not any(b["status"]=="Overdue" for b in e["customer_ledger_at_start"])
                    for e,t in zip(r["transfers"],tags))
        totals["zero_overdue_false_paid_events"] += extra
        totals["zero_overdue_false_paid_sims"] += bool(extra)
        totals["additional_broad_deductions"] += flags["broad"]["deducted"] and not flags["main"]["deducted"]
        hits = {"r1": sum(x["r1"] for x in r["resumes"]), "r2": sum(x["r2"] for x in r["resumes"]),
                "r3_main":flags["main"]["rule3_events"], "r3_broad":flags["broad"]["rule3_events"]}
        for k,n in hits.items():
            counters["rule_events"][k] += n
            counters["rule_sims"][k] += bool(n)
            counters["rule_sims_official_one"][k] += bool(n) and r["official"]
        for scope in ("main","broad"):
            mask = "+".join(k for k,hit in (("r1",r["r1"]),("r2",r["r2"]),("r3",flags[scope]["rule3"])) if hit)
            if mask:
                counters["overlap"][scope+"/"+mask] += 1
            totals["union_deducted_"+scope] += flags[scope]["deducted"]
    if tuple(len(strata[k]) for k in ("no_standard_transfer","standard_transfer","expired")) != (28,12,6) or not strata["expired"] <= strata["standard_transfer"]:
        raise ValueError("unexpected registered strata")
    summary, rates = {}, {}
    for k, data in metrics.items():
        rates[k] = {t:sum(data[t])/8 if None not in data[t] else None for t in order}
        summary[k] = {}
        for label, ids in strata.items():
            values = [v for t in ids for v in data[t]]
            summary[k][label] = {"tasks":len(ids), "sims":len(values), "unresolved":values.count(None),
                                 "passed":sum(values) if None not in values else None,
                                 "pass^1":sum(values)/len(values) if None not in values else None,
                                 "pass^8":sum(all(data[t]) for t in ids)/len(ids) if None not in values else None}
    return {"metrics":summary, "counts":dict(totals), **counters, "per_sim":sims, "rates":rates}


def compare_reports(a, b):
    ans = {}
    for k in a["rates"]:
        a_rates, b_rates = a["rates"][k], b["rates"][k]
        if None in a_rates.values() or None in b_rates.values():
            ans[k] = {"status":"unresolved"}
            continue
        diff,lo,hi = paired_bootstrap_diff_ci(a_rates, b_rates, n_boot=10000, alpha=0.05, seed=0)
        delta = b["metrics"][k]["all"]["passed"] - a["metrics"][k]["all"]["passed"]
        ans[k] = {"D":delta,"difference_pp":100*diff,"lower_pp":100*lo,"upper_pp":100*hi}
        if k=="main":
            ans[k]["decision"] = "archive" if delta<=9 else "retain" if delta>=16 and lo>0 else "no_further_investment"
    return ans


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    subs = ap.add_subparsers(dest="mode", required=True)
    ep = subs.add_parser("extract")
    ep.add_argument("--group", required=True, action="append", help="LABEL=/absolute/results.json")
    ep.add_argument("--out", required=True)
    rp = subs.add_parser("select-review")
    rp.add_argument("--extraction", type=Path, required=True)
    rp.add_argument("--judge", type=Path, required=True)
    rp.add_argument("--out", required=True)
    fp = subs.add_parser("freeze")
    fp.add_argument("--extraction", type=Path, required=True)
    fp.add_argument("--adjudications", type=Path, required=True)
    fp.add_argument("--out", required=True)
    sp = subs.add_parser("score")
    sp.add_argument("--extraction", type=Path, required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--pair", action="append", nargs=2, metavar=("A","B"), default=[])
    sg = sp.add_mutually_exclusive_group(required=True)
    sg.add_argument("--historical-rule-only", action="store_true")
    sg.add_argument("--frozen-adjudication", type=Path)
    sp.add_argument("--frozen-sha256")
    args = ap.parse_args()
    if args.mode == "extract":
        extract([tuple(g.split("=",1)) for g in args.group], args.out)
        return
    ex = args.extraction
    if args.mode == "select-review":
        j = json.loads(args.judge.read_bytes())
        selected = draw_review(json.loads((ex/"blind_inputs.json").read_bytes()),
                               json.loads((ex/"rule_labels.json").read_bytes()), j.get("rows",[]) if isinstance(j,dict) else j)
        write_json(new_directory(args.out)/"review_inputs.json",selected)
        return
    if args.mode == "freeze":
        packets = json.loads((ex/"blind_inputs.json").read_bytes())
        rows = freeze_rows(json.loads(args.adjudications.read_bytes()),packets)
        dst = new_directory(args.out)
        write_json(dst/"frozen.json",rows)
        frozen_hash = digest((dst/"frozen.json").read_bytes())
        (dst/"frozen.sha256").write_text(frozen_hash+"  frozen.json\n")
        print(frozen_hash)
        return
    groups = json.loads((ex/"private_records.json").read_bytes())
    verify_groups(groups)
    labels = None
    if args.frozen_adjudication:
        data = args.frozen_adjudication.read_bytes()
        if digest(data) != args.frozen_sha256:
            raise ValueError("frozen adjudication SHA-256 mismatch")
        entries = {}
        for group in groups.values():
            for r in group:
                for event in r["transfers"]:
                    eid = event["anonymous_id"]
                    evidence = packet_sha(blind_packet(event,eid))
                    if eid in entries or evidence != event["evidence_sha256"]:
                        raise ValueError(f"altered or repeated private event {eid}")
                    entries[eid] = evidence
        decisions = json.loads(data)
        for row in decisions:
            hashed = {k:v for k,v in row.items() if k!="decision_sha256"}
            if row.get("decision_sha256") != packet_sha(hashed):
                raise ValueError(f"frozen decision hash mismatch for {row['event_id']}")
        labels = final_labels(decisions, entries)
    reports = {k:report_group(rows,labels) for k,rows in groups.items()}
    pairs = {b+" minus "+a:compare_reports(reports[a],reports[b]) for a,b in args.pair}
    dst = new_directory(args.out)
    write_json(dst/"scores.json", {"method":"frozen" if labels is not None else "historical_rule_only",
                                  "frozen_sha256":args.frozen_sha256, "groups":reports, "pairs":pairs})


if __name__ == "__main__":
    main()


