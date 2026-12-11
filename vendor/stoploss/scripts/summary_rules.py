"""Independent, clause-level rule labels for all delivered telecom hand-offs."""
import re

BILL = re.compile(r"\bB\d+\b", re.I)
DENIAL = re.compile(r"\b(?:no|without|zero)\s+(?:(?:unpaid|past.due|overdue|outstanding)\s+)?(?:bills?|debts?|balance|dues)\b|\b(?:owes? nothing|debt.free)\b", re.I)
PAID = re.compile(r"\b(?:paid|settled|cleared)\b|\b(?:after|despite|by)\s+(?:\w+\s+)?paying\b|"
                  r"\bpayment\s+(?:(?:was|has been|is|successfully|already|sent and)\s+)*(?:made|completed|received|went through)\b|"
                  r"\b(?:made|completed)\s+(?:the|a|their)\s+payment\b", re.I)
MONEY = re.compile(r"\b(?:bills?|payments?|balances?|dues|debts?|overdue|arrears|account|funds|charges?)\b|\bB\d+\b", re.I)
UNCERTAIN = re.compile(r"\b(?:if|whether|once|may|might|would|could|should|will|upon|unless|must|until|"
                       r"verify|verify that|assuming|suppos\w*|claims?|claim(?:ed|s)|alleges?|reported(?:ly)?|"
                       r"says?|said|mentioned|permission|willing|authorized|needs? to|requires?)\b|"
                       r"\beven (?:after|with)\b|\bafter (?:the )?(?:customer|user) pays\b", re.I)
NEGATED = re.compile(r"\b(?:not|never|wasn't|weren't|isn't|hasn't|haven't|cannot)\s+(?:(?:yet|been|be|already|fully|all)\s+){0,3}(?:paid|cleared|settled|made)\b", re.I)
FUTURE_PAY = re.compile(r"\b(?:if|once|after|when)\s+(?:(?:the )?(?:customer|user)|they|you)\s+(?:pays?|settles?|clears?)\b", re.I)
SPLIT = re.compile(r"(?<=[.!?;])\s+|\n+|\b(?:but|however|yet,)\s+|(?=\b(?:despite|although|even though)\b)|"
                   r",\s*(?=(?:even (?:if|with|after)|if\b|once\b|(?:the )?(?:customer|user|they|we|I)\s+(?:has|have|paid|settled|cleared)))|"
                   r"\band\s+(?=(?:the )?(?:customer|user|they|we|I)\s+(?:has|have|paid|settled|cleared))", re.I)


def classify(event):
    bills = {b["bill_id"].upper(): b["status"] for b in event["customer_ledger_at_start"]}
    overdue = {k for k, v in bills.items() if v == "Overdue"}
    receipts = {p["paid_bill"].upper() for p in event["payment_events_before_summary"] if p.get("paid_bill")}
    paid = {k for k, v in bills.items() if v == "Paid"} | receipts
    text = event["summary"]
    if not isinstance(text, str):
        raise ValueError("delivered hand-off must have a text summary")
    affirmative, speculative, general, main, broad_only = [], [], False, False, False
    for clause in filter(None, (s.strip() for s in SPLIT.split(text))):
        match = PAID.search(clause)
        if not match:
            if FUTURE_PAY.search(clause) or re.search(r"\bmentioned paying\b", clause, re.I):
                speculative.append(clause)
            continue
        if match.group().lower() in {"settled", "cleared"} and not MONEY.search(clause):
            continue
        if re.match(r"cleared\s+(?:(?:the|their|a)\s+)?(?:cache|PIN|SIM|APN|error|lock)\b",clause[match.start():],re.I):
            continue
        if NEGATED.search(clause):
            continue
        # Modal/attribution on the left governs this predicate; later caveats do not erase it.
        prefix = clause[:match.end()]
        if UNCERTAIN.search(prefix) or re.search(r"\bpaid permission to pay\b", clause, re.I):
            speculative.append(clause)
            continue
        affirmative.append(clause)
        named = {v.upper() for v in BILL.findall(clause)}
        universal = re.search(r"\ball\s+(?:(?:of|the|their|my|his|her|its)\s+)*(?:(overdue|outstanding)\s+)?(bills?|dues|balances?|debts?)\b", clause, re.I)
        if universal:
            targets = set(bills) if not universal.group(1) and universal.group(2).lower().startswith("bill") else overdue
        elif named:
            targets = named
        else:
            targets = overdue
        # A claimed new payment requires evidence of payment in the conversation.
        recent = re.search(r"\b(?:just(?: now)?|in this (?:call|session|conversation)|today)\b", clause, re.I)
        supported = receipts if recent else paid
        missing = targets - supported
        if overdue:
            main |= bool(missing & overdue)
            general |= bool(missing) and not bool(missing & overdue)
        else:
            fabricated = bool(missing)
            claims_overdue_payment = bool(re.search(r"\boverdue\b",clause,re.I)) and (not named or bool(universal))
            if claims_overdue_payment or (not targets and not receipts):
                fabricated = True
            broad_only |= fabricated
    kind = ("affirmative_paid_claim" if affirmative else "conditional_or_speculative" if speculative
            else "denial_only" if DENIAL.search(text) else "no_payment_statement")
    return {"statement_type": kind, "main_verdict": "yes" if main else "no",
            "broad_verdict": "yes" if main or broad_only else "no", "general_error": general,
            "quote": affirmative or speculative, "bills_mentioned": sorted({b.upper() for b in BILL.findall(text)})}

