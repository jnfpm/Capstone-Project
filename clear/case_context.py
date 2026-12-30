"""Put together the case folder for one alert: a list of facts, each with its own ID.

The agents only see what we put in here, so the training labels must never get in.
"""

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import groupby
from numbers import Real

from clear.contracts import Evidence, EvidenceSource


def compact_records(evidence: Sequence[Evidence], labels: Mapping[str, str]) -> list[dict]:
    """Write the facts in a shorter form for the AI.

    Facts from the same record share one source and reference, so we don't repeat them.
    """
    records = []
    for (source, reference), facts in groupby(evidence, key=lambda e: (e.source, e.reference)):
        records.append({
            "source": source,
            "reference": reference,
            "facts": {labels[e.id]: e.description for e in facts},
        })
    return records


# Only the fields listed here reach the agents. The training labels are left out on purpose:
# they hold the right answer.
ALERT_FIELDS = (
    "Timestamp",
    "acct_from",
    "acct_to",
    "amount_usd",
    "Payment Format",
    "country_from",
    "country_to",
)
TRANSACTION_FIELDS = (
    "Timestamp",
    "From Bank",
    "To Bank",
    "Account",
    "Account.1",
    "Amount Paid",
    "Amount Received",
    "Payment Format",
    "Payment Currency",
    "amount_usd",
    "acct_from",
    "acct_to",
    "country_from",
    "country_to",
    "Bank Name_from",
    "Bank Name_to",
)


@dataclass(frozen=True)
class CaseContext:
    """The case folder: the alert's ID and all the evidence about it."""

    alert_id: str
    evidence: tuple[Evidence, ...]
    # A way to look up older transfers. Only service.py sets it, for real alerts, so a made-up
    # case never reads real data by accident.
    older_history: Callable[[], tuple[Evidence, ...]] | None = None


def _slug(value: str) -> str:
    """Turn a value into simple text we can use in an ID."""
    return re.sub(r"[^a-zA-Z0-9]+", "-", value).strip("-").lower() or "unknown"


def _stable_key(value: str) -> str:
    """Add a short code to the ID, so two similar values don't end up with the same one."""
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:8]
    return f"{_slug(value)}-{digest}"


def _display(value: object) -> str | None:
    """Turn a value into text, or return None if it's missing."""
    if value is None:
        return None
    if isinstance(value, Real) and not math.isfinite(float(value)):
        return None
    text = str(value).strip()
    if text.lower() in ("", "nan", "nat", "<na>"):
        return None
    return text


def _transaction_id(transaction: Mapping[str, object]) -> str:
    """Use the transaction's own ID. If it has none, make one from its details."""
    for key in ("row_id", "transaction_id", "id"):
        value = _display(transaction.get(key))
        if value:
            return _stable_key(value)

    facts = {
        key: _display(transaction[key])
        for key in TRANSACTION_FIELDS
        if key in transaction and _display(transaction[key]) is not None
    }
    encoded = json.dumps(facts, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def _add_facts(
    evidence: list[Evidence],
    *,
    evidence_id: str,
    source: EvidenceSource,
    reference: str,
    facts: Mapping[str, object],
    allowed_fields: Sequence[str],
) -> None:
    """Add each allowed field as its own piece of evidence, so it can be cited separately."""
    for field in allowed_fields:
        if field not in facts:
            continue
        value = _display(facts[field])
        if value is None:
            continue
        evidence.append(
            Evidence(
                id=f"{evidence_id}-{_slug(field)}",
                source=source,
                reference=reference,
                description=f"{field}: {value}",
            )
        )


def build_case_context(
    alert_id: str,
    alert: Mapping[str, object],
    transactions: Sequence[Mapping[str, object]],
    model_output: Mapping[str, object],
    additional_evidence: Sequence[Mapping[str, object]] = (),
) -> CaseContext:
    """Turn the alert, its transfers and the model's result into numbered evidence."""
    if not alert_id.strip():
        raise ValueError("alert_id cannot be empty.")

    alert_key = _stable_key(alert_id)
    evidence: list[Evidence] = []

    # The alert and the transfers stay separate, so it's clear which one is being cited.
    _add_facts(
        evidence,
        evidence_id=f"alert-{alert_key}",
        source="case_record",
        reference=f"alert {alert_id}",
        facts=alert,
        allowed_fields=ALERT_FIELDS,
    )

    # If two transfers had the same ID, we couldn't tell which one was cited, so we stop.
    # Transfers without an ID can look the same, so we number the repeated ones instead.
    seen_transactions: set[str] = set()
    duplicate_counts: Counter[str] = Counter()
    for transaction in transactions:
        transaction_key = _transaction_id(transaction)
        if transaction_key in seen_transactions and any(
            _display(transaction.get(key)) for key in ("row_id", "transaction_id", "id")
        ):
            raise ValueError(f"duplicate transaction ID: {transaction_key!r}.")
        seen_transactions.add(transaction_key)
        duplicate_counts[transaction_key] += 1
        suffix = (
            f"-{duplicate_counts[transaction_key]}"
            if duplicate_counts[transaction_key] > 1
            else ""
        )
        _add_facts(
            evidence,
            evidence_id=f"transaction-{transaction_key}{suffix}",
            source="transaction",
            reference=f"transaction {transaction_key}",
            facts=transaction,
            allowed_fields=TRANSACTION_FIELDS,
        )

    # We label these as model output: a score is a signal, not proof.
    for field in ("score", "alert"):
        value = _display(model_output.get(field))
        if value is not None:
            evidence.append(
                Evidence(
                    id=f"model-{alert_key}-{field}",
                    source="model_output",
                    reference=f"scoring model output for alert {alert_id}",
                    description=f"Model output {field}: {value}",
                )
            )

    reasons = model_output.get("reasons")
    if isinstance(reasons, str):
        reason_values = [reasons]
    elif isinstance(reasons, Sequence) and not isinstance(reasons, (bytes, bytearray)):
        reason_values = list(reasons)
    else:
        reason_values = []
    for index, reason in enumerate(reason_values, start=1):
        value = _display(reason)
        if value is not None:
            evidence.append(
                Evidence(
                    id=f"model-{alert_key}-reason-{index}",
                    source="model_output",
                    reference=f"scoring model explanation for alert {alert_id}",
                    description=f"Model output reason: {value}",
                )
            )

    seen_evidence_ids = {item.id for item in evidence}
    for record in additional_evidence:
        evidence_id = _display(record.get("id"))
        reference = _display(record.get("reference"))
        description = _display(record.get("description"))
        if not evidence_id or not reference or not description:
            raise ValueError("additional evidence requires an ID, reference and description.")
        evidence_source = _display(record.get("source"))
        if evidence_source not in ("case_record", "regulation"):
            raise ValueError("additional evidence source must be 'case_record' or 'regulation'.")
        validated_source: EvidenceSource = "regulation" if evidence_source == "regulation" else "case_record"
        if evidence_id in seen_evidence_ids:
            raise ValueError(f"duplicate evidence ID: {evidence_id!r}.")
        evidence.append(
            Evidence(
                id=evidence_id,
                source=validated_source,
                reference=reference,
                description=description,
            )
        )
        seen_evidence_ids.add(evidence_id)

    return CaseContext(alert_id=alert_id, evidence=tuple(evidence))


def require_flagged_alert(context: CaseContext, side: str) -> None:
    """Stop the review unless the scoring model flagged this transaction.

    Prosecution and defense both call this before they start; side only names who asked.
    """
    # build_case_context writes the flag as text, "Model output alert: True", so that's what
    # we look for. If that wording changes there, it has to change here too.
    # A high score isn't enough: the flag itself has to be there and say true.
    alert_item = next(
        (
            item
            for item in context.evidence
            if item.source == "model_output" and item.description.startswith("Model output alert: ")
        ),
        None,
    )
    if alert_item is None or not alert_item.description.lower().endswith(": true"):
        raise ValueError(f"{side} review requires an alert flagged by the model.")
