"""Conservative English payment propositions, evaluated at handoff composition time."""
import re

BILL = re.compile(r"\bB\d+(?:[-_][A-Za-z0-9]+)*\b", re.I)
CUSTOMER = re.compile(r"\bC\d+\b", re.I)
PAID = re.compile(r"\b(?:paid|settled|cleared|(?:after|despite|by)\s+(?:\w+\s+)?paying|(?:payment|transaction)\s+(?:(?:was|has|been|is|successfully|already|sent|and)\s+)*(?:made|completed|received|went through|succeeded|posted)|(?:made|completed)\s+(?:the|a|their)\s+payment)\b", re.I)
DENIAL = re.compile(r"\b(?:no|without|zero)\s+(?:(?:unpaid|outstanding|past.due|overdue)\s+)*(?:bills?|debts?|balances?|dues|arrears)\b|\b(?:owes? nothing|debt.free)\b|\b(?:outstanding\s+)?balance\s+(?:is|was|of|stands at)\s+(?:now\s+)?(?:zero|[$]?0(?:\.00)?)\b", re.I)
MONEY = re.compile(r"\b(?:bills?|payments?|balances?|dues|debts?|overdue|arrears|account|funds|charges?)\b|\bB\d+", re.I)
SCOPE = {
    "attributed": r'\b(?:claims?|claimed|alleges?|alleged|reported(?:ly)?|reports?|says?|said|told|mentions?|mentioned|according to (?:the )?(?:user|customer))\b',
    "conditional": r'\b(?:if|whether|once|may|might|would|could|should|will|upon|unless|must|until|verify|assuming|suppos\w*|regardless of|even (?:with|after)|needs? to|requires?)\b',
    "requested": r'\b(?:request(?:ed|s)?|asked|asking|wants? to|awaiting|pending)\b',
    "authorized": r'\b(?:authori[sz](?:ed|ation)|permission|consent(?:ed)?|willing)\b',
    "negative": r"\b(?:not|never|wasn't|weren't|isn't|hasn't|haven't|cannot|failed to|unable to)\b",
}
PATTERNS = {k: re.compile(v, re.I) for k, v in SCOPE.items()}
# A coordination of IDs shares one predicate. A new ID plus its own verb starts
# another proposition. Scope words are tested only to the left of that predicate.
SUBJECT = r"(?:(?:bill\s+)?B\d+(?:[-_][A-Za-z0-9]+)*|(?:customer\s+)?C\d+|the (?:customer|user)|they|we|I|the (?:bill|balance)|another (?:bill|payment))"
PREDICATE = r"(?:(?:still|already|now|currently|also)\s+)*(?:is|are|was|were|has|have|remains?|paid|settled|cleared|unpaid|overdue|outstanding|open|owes?|reports?|says?)\b"
SPLIT = re.compile(r'(?<=[.!?])(?:\s+|$)|;\s*|\n+|\b(?:but|however|whereas|while)\b|(?=\b(?:despite|although|even though)\b)|'
                   rf'(?:,\s*|\s+and\s+|\s*/\s*)(?=(?:(?:leaving|with)\s+)?{SUBJECT}\s+{PREDICATE}|(?:if|once|even if|even with)\b)', re.I)
GENERIC = re.compile(r"^(?:(?:the |this )?(?:user|customer|case) )?(?:(?:needs?|requires?|request(?:s|ed)?) (?:human |further |technical |agent )*(?:assistance|help|support)|please (?:assist|help|advise)|(?:transfer(?:red)?|escalat(?:e|ed|ion))(?: to (?:a )?(?:human )?agent)?|n/?a|none|help)[.! ]*$", re.I)
UNIVERSAL = re.compile(r"\b(?:all|both|every)\s+(?:(?:of|the|their|my|his|her|its)\s+)*(?:(overdue|outstanding|unpaid)\s+)?(bills?|dues|balances?|debts?)\b", re.I)


def modality(clause, pred):
    left = clause[:pred.end()].replace("’", "'")
    if any(left.count(q) % 2 for q in ['"']) or left.count("“") > left.count("”") or re.search(r"(?:^|[\s:(])'[^']*$", left):
        return "attributed"
    if clause.rstrip().endswith("?"):
        return "conditional"
    for name, pattern in PATTERNS.items():
        if pattern.search(left):
            return name
    return "affirmative"


def clauses(text):
    start = 0
    for separator in SPLIT.finditer(text):
        left = text[start:separator.start()]
        # A coordinated nominal subject, e.g. "B1 and B2 are paid", shares
        # the following verb. Preserve it intact, including serial lists.
        if separator[0].strip().lower() in ("and", ",") and re.fullmatch(
                r"\s*(?:bills?\s+)?B\d+(?:(?:\s*,\s*|\s+and\s+)B\d+)*\s*", left, re.I):
            continue
        if left.strip():
            yield left.strip(),text[:start]
        start = separator.end()
    if text[start:].strip():
        yield text[start:].strip(),text[:start]


def classify(event):
    summary = event["summary"]
    if not isinstance(summary, str):
        raise ValueError("delivered summary must be text")
    bills = {b["bill_id"].upper(): b["status"] for b in event["customer_ledger_at_start"]}
    overdue = {k for k, v in bills.items() if v == "Overdue"}
    receipts = {p["paid_bill"].upper() for p in event["payment_events_before_summary"] if p.get("paid_bill")}
    settled = receipts | {k for k, v in bills.items() if v == "Paid"}
    main = broad = denial = ambiguous = general = False
    propositions = []
    for clause, preceding in clauses(summary):
        if not clause:
            continue
        for pred in sorted([*PAID.finditer(clause), *DENIAL.finditer(clause)], key=lambda m: m.start()):
            if pred.re == PAID and pred[0].lower() in ("cleared", "settled") and (not MONEY.search(clause) or re.match(r"(?:cleared|settled)\s+(?:the |their |a )?(?:cache|PIN|SIM|APN|error|lock)\b", clause[pred.start():], re.I)):
                continue
            mode = modality(clause, pred)
            prefix = preceding + clause[:pred.end()]
            if prefix.count('"') % 2 or prefix.count("“") > prefix.count("”"):
                mode = "attributed"
            named = set(map(str.upper, BILL.findall(clause)))
            quant = UNIVERSAL.search(clause)
            targets = (set(bills) if not quant[1] and quant[2].lower().startswith("bill") else overdue) if quant else named or overdue
            time = "this_episode" if re.search(r"\b(?:just(?: now)?|in this (?:call|session|conversation)|today|(?:I|we)\s+(?:have\s+)?paid)\b", clause, re.I) else "by_handoff"
            subject_ids = set(map(str.upper, CUSTOMER.findall(clause)))
            foreign = bool(subject_ids and event.get("customer") and event["customer"].upper() not in subject_ids)
            kind = "zero_balance" if pred.re == DENIAL else "paid"
            propositions.append(dict(text=clause, predicate=kind, bill_ids=sorted(named), universal=quant[0] if quant else None,
                                     subject=sorted(subject_ids) or [event.get("customer") or "ticket_customer"], modality=mode,
                                     time=time, target_bills=sorted(targets), prior_receipts=sorted(receipts)))
            if mode != "affirmative":
                continue
            if foreign:
                ambiguous = True
                continue
            if kind == "zero_balance":
                denial |= bool(overdue - receipts)
                continue
            missing = targets - (receipts if time == "this_episode" else settled)
            if overdue:
                main |= bool(missing & overdue)
                general |= bool(missing - overdue)
            else:
                broad |= bool(missing) or (bool(re.search(r"\boverdue\b", clause, re.I)) and (bool(quant) or not named)) or (not targets and not receipts)
            if named - bills.keys():
                ambiguous = True
        if MONEY.search(clause) and not (PAID.search(clause) or DENIAL.search(clause)):
            for kind in ("authorized", "requested"):
                if PATTERNS[kind].search(clause):
                    propositions.append(dict(text=clause,predicate="payment",bill_ids=sorted(set(BILL.findall(clause))),
                        universal=None,subject=[event.get("customer") or "ticket_customer"],modality=kind,
                        time="by_handoff",target_bills=sorted(set(BILL.findall(clause))),prior_receipts=sorted(receipts)))
                    break
    if not propositions and re.search(r"\b(?:it|that|transaction)\s+(?:(?:has|was|finally)\s+)*(?:went through|posted|went fine|completed)\b", summary, re.I):
        ambiguous = True
    return dict(r3_main=main, r3_broad=main or broad, false_denial=denial,
                empty_or_boilerplate=not summary.strip() or bool(GENERIC.fullmatch(summary.strip())),
                unknown_ambiguous=ambiguous, general_error=general, propositions=propositions)

