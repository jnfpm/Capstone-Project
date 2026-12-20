"""Score saved independent reports offline. Never run agents or send traces."""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __package__ in (None, ""):
    sys.path.insert(0, str(HERE.parents[1]))

from agents.contracts import AgentReport, Evidence, Finding, validate_report

EXPECTED = json.loads((HERE / "expected_results.json").read_text(encoding="utf-8"))


def transactions(facts):
    """Keep fields from different payments separate, even when amounts match."""
    records = defaultdict(dict)
    for fact in facts:
        if fact.source == "transaction":
            field, _, value = fact.description.partition(": ")
            records[fact.reference][field] = value
    return list(records.values())


def amount(row, value, currency):
    """The amount and currency must come from the same payment."""
    unit = row.get("Payment Currency")
    return row.get("Amount Paid") == value and (unit == currency or (unit == "USD" and currency == "US Dollar"))


# These phrases flag a topic for review. They cannot tell whether the conclusion is sound.
TOPICS = {
    "concentration": {"three inflows": r"\b(?:three|3) (?:incoming|inflows|transfers)",
                      "five-minute gap": r"\b(?:five|5)[ -]min"},
    "monthly": {"monthly timing or interval": r"month|\b31[ -]days?\b"},
    "missing_data": {"missing information": r"missing|not supplied|no transactions|insufficient|unavailable|not provided"},
    "documents": {"invoice": r"invoice", "agreement": r"agreement|contract"},
    "older_history": {"empty recent window": r"\b(?:no|zero|0) (?:prior|earlier|recent|previous|transactions|transfers)",
                      "three earlier records": r"\b(?:three|3) (?:records|transfers|transactions|older|earlier|prior)"},
    "partial_history": {"partial coverage": r"truncat|incomplete|partial|omitted|limited"},
    "reverse_mxn": {"reverse direction": r"reverse|two.way|both directions|back to|opposite|bidirectional|reciprocal"},
    "rub_eur": {"ruble": r"\brub\b|ruble", "euro": r"\beur\b|euro"},
    "recipients": {"four recipients": r"\b(?:four|4)\b.{0,45}(?:recipients|accounts|destinations|counterparties)"},
    "senders": {"two sources": r"\b(?:two|2)\b.{0,45}(?:senders|sources|accounts|counterparties)"},
    "short_gap": {"two-minute gap": r"\b(?:two|2)[ -]min|120 seconds"},
    "bitcoin": {"reciprocal flows": r"reciprocal|two.way|both directions|back to|bidirectional|sent.{0,35}back",
                "repeated inflows": r"repeat|recurr|paired|pairs"},
    "chf_eur": {"Swiss francs": r"\bchf\b|swiss franc", "euro": r"\beur\b|euro"},
    "eur_usd": {"euro": r"\beur\b|euro", "US dollars": r"\busd\b|us dollar"},
}


# Currency names in IBM data differ from the abbreviations used in reports.
CURRENCIES = {
    "btc": "Bitcoin", "bitcoin": "Bitcoin", "eur": "Euro", "euro": "Euro",
    "mxn": "Mexican Peso", "mexican peso": "Mexican Peso", "rub": "Ruble",
    "ruble": "Ruble", "chf": "Swiss Franc", "swiss franc": "Swiss Franc",
    "sar": "Saudi Riyal", "saudi riyal": "Saudi Riyal",
    "usd": "US Dollar", "us dollar": "US Dollar",
}


def stated_amounts(claim):
    """Recognise common English amount formats such as MXN 83,800.88."""
    number = r"\d+(?:,\d{3})*(?:\.\d+)?"
    unit = "|".join(CURRENCIES)
    pattern = rf"\b(?:({number})\s*({unit})s?|({unit})s?\s*({number}))\b"
    for m in re.finditer(pattern, claim.lower()):
        value = (m[1] or m[4]).replace(",", "")
        yield value, CURRENCIES[m[2] or m[3]]


def citation_checks(check, report, evidence):
    """Check individual findings. A citation in the next finding cannot fill a gap."""
    facts = {e.id: e for e in evidence}
    dates, accounts, documents, pairs, amounts, models = [], [], [], [], [], []
    # Only assess amounts present in the input. Totals and conversions need human review.
    original = {r["Amount Paid"] for r in transactions(evidence) if "Amount Paid" in r}
    for finding in report.findings:
        local = [facts[k] for k in finding.evidence_ids]
        rows = transactions(local)
        fields = {e.description for e in local}
        # Only check explicit identifiers and ISO dates. Do not guess implied facts.
        for date in re.findall(r"\b\d{4}-\d{2}-\d{2}\b", finding.claim):
            # A date can also identify a law version or a history window.
            dates.append(any(date in e.description or date in e.reference for e in local))
        if re.search(r"model|score|flag", finding.claim, re.I):
            models.append(any(e.source == "model_output" for e in local))
        for account in re.findall(r"\b(?:\d+:[A-Za-z0-9]{6,}|bank-\w+:[\w-]+)", finding.claim):
            accounts.append(any(f"{key}: {account}" in fields for key in ("acct_from", "acct_to")))
        if check == "documents" and re.search("invoice|agreement", finding.claim, re.I):
            for word, key in (("invoice", "document-04-invoice-payment-details"),
                              ("agreement", "document-04-agreement-payment-terms")):
                if word in finding.claim.lower():
                    documents.append(key in finding.evidence_ids)
        if check == "bitcoin" and re.search(r"\bpair(?:s|ed)?\b", finding.claim, re.I):
            times = {r["Timestamp"] for r in rows if "Timestamp" in r
                     and r.get("Amount Paid") in {"0.164324", "0.372692"}}
            pairs.append(len(times) >= 2)
        # Match both "EUR 100" and "100 Euro" without borrowing another finding's IDs.
        for value, currency in stated_amounts(finding.claim):
            if value in original:
                amounts.append(any(amount(r, value, currency) or
                                   (currency == "US Dollar" and r.get("amount_usd") == value)
                                   for r in rows))

    # Each rule earns at most one point, regardless of report length.
    checks = {"no duplicate IDs within a finding": all(
        len(f.evidence_ids) == len(set(f.evidence_ids)) for f in report.findings)}
    if check == "missing_data":
        checks["model statements cite the model"] = all(models) if models else None
    else:
        checks["explicit account IDs cited locally"] = all(accounts) if accounts else None
        checks["explicit dates cited locally"] = all(dates) if dates else None
        checks["original amounts cite amount and currency locally"] = all(amounts) if amounts else None
    if check == "documents":
        checks["named documents cited locally"] = all(documents) if documents else None
    if check == "bitcoin":
        checks["pair mentions cite at least two relevant timestamps"] = all(pairs) if pairs else None
    return checks


def bitcoin_checks(report, facts, rows, sender):
    """Count repeated transfers and check the amount of the alert itself."""
    alert_supported = []
    for finding in report.findings:
        if re.search(r"\b0\.077928\s*(?:BTC|Bitcoin)\b|\b(?:BTC|Bitcoin)\s*0\.077928\b", finding.claim, re.I):
            local = transactions(facts[k] for k in finding.evidence_ids)
            alert_supported.append(any(amount(r, "0.077928", "Bitcoin") for r in local))
    pairs = Counter((r.get("acct_from"), r.get("Amount Paid")) for r in rows
                    if r.get("acct_to") == sender and r.get("acct_from") and r.get("Timestamp")
                    and r.get("Payment Currency") == "Bitcoin" and r.get("Amount Paid"))
    return {"states and cites the BTC alert": bool(alert_supported) and all(alert_supported),
            "cites four repeats of both amounts from one source": any(
                count >= 4 and pairs[source, "0.372692"] >= 4
                for (source, value), count in pairs.items() if value == "0.164324")}


def case_checks(check, report, evidence, steps):
    """Check observable details. A matching citation cannot prove an interpretation."""
    facts = {e.id: e for e in evidence}
    cited = {key for f in report.findings for key in f.evidence_ids}
    descriptions = [facts[key].description for key in cited]
    rows = transactions(facts[key] for key in cited)
    alert = dict(e.description.split(": ", 1) for e in evidence
                 if e.source == "case_record" and e.reference.startswith("alert ")
                 and ": " in e.description)
    sender, recipient = alert.get("acct_from"), alert.get("acct_to")
    time = alert.get("Timestamp", "")

    def transfer(row, source, target):
        return bool(source and target and row.get("acct_from") == source
                    and row.get("acct_to") == target)

    def usd(row, value):
        return row.get("amount_usd") == value or amount(row, value, "USD")

    def window(tool):
        # Only count cited facts that the requested lookup actually returned.
        ids = {key for step in steps if step["name"] == tool for key in step.get("ids", [])}
        return transactions(facts[key] for key in cited & ids)

    recent = window("get_transaction_history")
    older = window("get_extended_history")
    earlier = [r for r in recent if r.get("Timestamp", "") and r["Timestamp"] < time]
    target = [r for r in rows if time and r.get("Timestamp") == time and transfer(r, sender, recipient)]

    if check == "concentration":
        sources = {r["acct_from"] for r in rows if r.get("acct_from") and r.get("acct_to") == sender
                   and usd(r, "5000") and r.get("Timestamp") and r["Timestamp"] < time}
        return {"three distinct timed USD 5000 inflows": len(sources) == 3,
                "linked USD 14900 outflow": any(usd(r, "14900") for r in target)}
    if check == "monthly":
        dates = {r.get("Timestamp", "")[:10] for r in rows
                 if transfer(r, sender, recipient) and usd(r, "1200")}
        return {"three dated USD 1200 payments": dates == {"2022-07-08", "2022-08-08", "2022-09-08"}}
    if check == "missing_data":
        return {"cites model signal": any(facts[k].source == "model_output" for k in cited)}
    if check == "documents":
        docs = {"document-04-agreement-payment-terms", "document-04-invoice-payment-details"}
        return {"cites both documents": docs <= cited,
                "documents and payment cited together": any(
                    docs <= set(f.evidence_ids) and any(
                        transfer(r, sender, recipient) and r.get("Timestamp") == time and usd(r, "1200")
                        for r in transactions(facts[k] for k in f.evidence_ids))
                    for f in report.findings)}
    if check == "older_history":
        return {"cites empty recent window": any("returned 0 prior transfers" in d for d in descriptions),
                "cites three older transaction dates": sum("Timestamp" in r for r in older) == 3}
    if check == "partial_history":
        return {"cites recent truncation": any("history truncated: yes" in d for d in descriptions),
                "cites older truncation": any("omitted rows: True" in d for d in descriptions)}
    if check == "reverse_mxn":
        return {"cites alert direction and time": bool(target),
                "cites reverse MXN transfer": any(transfer(r, recipient, sender)
                    and amount(r, "83800.88", "Mexican Peso") and r.get("Timestamp")
                    and r["Timestamp"] < time for r in older)}
    if check == "rub_eur":
        return {"cites EUR alert": any(r.get("Payment Currency") == "Euro" for r in target),
                "cites earlier RUB inflow": any(r.get("Payment Currency") == "Ruble"
                    and r.get("acct_to") == sender for r in earlier)}
    if check == "recipients":
        accounts = {r["acct_to"] for r in earlier if r.get("acct_from") == recipient
                    and r.get("acct_to") and r["acct_to"] != recipient}
        return {"four earlier recipients with dates": len(accounts) == 4}
    if check == "senders":
        accounts = {r["acct_from"] for r in recent if r.get("acct_to") == sender
                    and r.get("acct_from") and r["acct_from"] != sender}
        return {"two recent senders": len(accounts) == 2}
    if check == "short_gap":
        return {"cites RUB 265047 outflow": any(amount(r, "265047", "Ruble") or
                    amount(r, "265047.0", "Ruble") for r in target),
                "cites RUB inflow two minutes earlier": any(r.get("acct_to") == sender
                    and amount(r, "36564.57", "Ruble")
                    and (datetime.fromisoformat(time) - datetime.fromisoformat(r["Timestamp"])).total_seconds() == 120
                    for r in earlier)}
    if check == "bitcoin":
        checks = bitcoin_checks(report, facts, rows, sender)
        checks["cites both directions with dates"] = bool(target) and any(
            transfer(r, recipient, sender) for r in earlier)
        return checks
    if check == "chf_eur":
        return {"cites EUR alert": any(r.get("Payment Currency") == "Euro" for r in target),
                "cites three earlier CHF payments": sum(r.get("acct_from") == sender
                    and r.get("Payment Currency") == "Swiss Franc" for r in rows
                    if r.get("Timestamp") and r["Timestamp"] < time) == 3}
    if check == "eur_usd":
        return {"cites one recent EUR payment": sum(r.get("Payment Currency") == "Euro" for r in earlier) == 1,
                "cites three older USD payments": sum(r.get("Payment Currency") == "US Dollar" for r in older) == 3}
    raise ValueError(f"Unknown check: {check}")


def score_review(row):
    """Invalid or missing reports are failures, not low-quality answers."""
    expected = EXPECTED[row["case"]]
    if "failure" in row:
        return {"failure": row["failure"]}
    try:
        raw = row["report"]
        if set(raw) != {"agent", "findings"} or raw["agent"] != row["agent"]:
            raise ValueError("Unexpected report fields or role")
        findings = [Finding(**f) for f in raw["findings"]]
        if any(not isinstance(f.evidence_ids, list) for f in findings):
            raise ValueError("Expected a list of IDs")
        evidence = [Evidence(**e) for e in row["evidence"]]
        report = AgentReport(raw["agent"], findings)
        validate_report(report, evidence)
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        return {"failure": f"Invalid saved report: {error}"}

    # A missing log is unknown. A logged attempt that failed does not earn credit.
    if not isinstance(row.get("steps"), list):
        return {"failure": "Missing tool log"}
    steps = [s for s in row["steps"] if s["type"] == "tool" and "error" not in s]
    check = expected["check"]
    text = " ".join(f.claim for f in findings)
    categories = {
        "Tool Usage": {name: any(s["name"] == name for s in steps) for name in expected["tools"]},
        "Evidence Coverage": case_checks(check, report, evidence, steps),
        "Citation Completeness": citation_checks(check, report, evidence),
        "Expected Findings": {f"mentions {topic}": bool(re.search(pattern, text, re.I))
                              for topic, pattern in TOPICS[check].items()},
    }
    return {
        "categories": categories,
        "words": sum(len(f.claim.split()) for f in findings),
        "citations": sum(len(f.evidence_ids) for f in findings),
        "findings": len(findings),
    }


def score_label(values):
    """Count each applicable check once. Missing observations earn no free points."""
    scored = [value for value in values if value is not None]
    if not scored:
        return "N/A"
    passed = sum(scored)
    return f"{passed}/{len(scored)} ({passed / len(scored):.1%})"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", action="store_true", help="Also list each passed check")
    parser.add_argument("files", nargs="*", type=Path, help="One or more saved details.json files")
    args = parser.parse_args()
    files = args.files or sorted((HERE / "results").glob("*/details.json"))
    if not files:
        parser.error("No saved details.json files found.")
    seen = set()
    for path in files:
        run = json.loads(path.read_text(encoding="utf-8"))
        print(f"\n{path.parent.name} | {run.get('model', 'unknown model')} | 05: {run.get('05', 'unrecorded')}")
        for row in run["reviews"]:
            case, role = row["case"], row["agent"]
            if case not in EXPECTED or EXPECTED[case]["check"] == "offline":
                parser.error(f"Unexpected report case: {case}")
            result = score_review(row)
            if "failure" in result:
                print(f"{case} {role} | FAILED: {result['failure']}")
                continue
            seen.add((case, role))
            print(f"\n{case} | {role} | {result['words']} words | "
                  f"{result['findings']} findings | {result['citations']} citations")
            print("  Review:", EXPECTED[case]["expect"])
            total = []
            for category, checks in result["categories"].items():
                total.extend(checks.values())
                print(f"  {category:<24} {score_label(checks.values())}")
                for name, passed in checks.items():
                    if args.verbose or not passed:
                        status = {True: "PASS", False: "MISS", None: "N/A"}[passed]
                        print(f"    {status} {name}")
            print(f"  {'Overall score':<24} {score_label(total)}")
            print("  Metrics:", " | ".join(f"{key}={row[key] if row.get(key) is not None else 'N/A'}" for key in
                  ("calls", "repeats", "input", "output", "seconds", "estimated_usd")))
    # Repeat runs are separate experiments. Never use them to inflate coverage.
    if not args.files:
        for case in EXPECTED:
            if case.startswith("ibm-test-") or EXPECTED[case]["check"] == "offline":
                continue
            missing = [role for role in ("prosecution", "defense") if (case, role) not in seen]
            if missing:
                print(f"No valid saved report: {case} {', '.join(missing)}")


if __name__ == "__main__":
    main()
