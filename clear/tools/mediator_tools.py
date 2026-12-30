"""The tools the mediator uses to check the debate before it gives its assessment. They only read.

The mediator chooses which points to check and in what order. The tools work out what a model
easily gets wrong when it reads a long list of facts: the order of transfers, the time between
them, whether their currencies match and who paid whom. They also let it reread one debate point
or one piece of evidence in full.
"""

from __future__ import annotations

import json
from datetime import datetime
from itertools import pairwise
from typing import TYPE_CHECKING

from clear import config, tracing
from clear.agents.chat_agent import ChatTool, ToolExecutionError, run_tool_loop
from clear.contracts import debate_record, pending_findings, unrebutted_objections
from clear.llm import evidence_labels
from clear.prompts import MEDIATOR_INVESTIGATION_PROMPT

if TYPE_CHECKING:
    from clear.case_context import CaseContext
    from clear.orchestrator import DebateResult

# The mediator can make up to 6 lookups. It only checks a debate that is already written.
MEDIATOR_LOOKUPS = 6
MAX_COMPARED_TRANSFERS = 6
MAX_EVIDENCE_ITEMS = 10


def _duration(seconds: float) -> str:
    """Write a time span the way an analyst reads it, such as '1 day 2 h 5 min'."""
    minutes = round(abs(seconds) / 60)
    days, minutes = divmod(minutes, 24 * 60)
    hours, minutes = divmod(minutes, 60)
    parts = [f"{days} day{'s' if days != 1 else ''}"] if days else []
    if hours:
        parts.append(f"{hours} h")
    if minutes or not parts:
        parts.append(f"{minutes} min")
    return " ".join(parts)


class MediatorInvestigation:
    """The mediator's checks for one debate. It runs once, even if the mediator is asked twice."""

    def __init__(self, context: CaseContext, debate: DebateResult, *, compact: bool = True):
        self.context = context
        self.debate = debate
        # The same short labels (E1, E2...) the mediator sees in its assessment prompt.
        self.labels = evidence_labels(context.evidence, compact=compact)
        self.by_label = {self.labels[e.id]: e for e in context.evidence}
        self.remaining = MEDIATOR_LOOKUPS
        self.comparisons: list[dict] = []
        self.tool_log: tuple[str, ...] = ()
        self.done = False
        self.error: str | None = None

    # Records of transfers: the alert itself and every transaction in the case.
    def _transfers(self) -> dict[str, dict[str, tuple[str, str]]]:
        records: dict[str, dict[str, tuple[str, str]]] = {}
        for item in self.context.evidence:
            if item.source == "transaction" or (
                item.source == "case_record" and item.reference == f"alert {self.context.alert_id}"
            ):
                field, _, value = item.description.partition(": ")
                records.setdefault(item.reference, {})[field] = (value, self.labels[item.id])
        return records

    def _count(self):
        # The model can ask for several things in one round, so we count every lookup.
        if self.remaining == 0:
            raise ToolExecutionError("Mediator lookup limit reached. Write the assessment now.")
        self.remaining -= 1

    def compare_transactions(self, args: dict) -> dict:
        references = args.get("references")
        if (
            set(args) != {"references"} or not isinstance(references, list)
            or not all(isinstance(value, str) for value in references)
            or not 2 <= len(set(references)) <= MAX_COMPARED_TRANSFERS
        ):
            raise ToolExecutionError(
                f"Give 2 to {MAX_COMPARED_TRANSFERS} different transfer references, "
                "such as 'transaction in-1-16e990e6'."
            )
        self._count()
        records = self._transfers()
        # A bare key without 'transaction ' is accepted too.
        full = {ref: ref if ref in records else f"transaction {ref}" for ref in references}
        unknown = [ref for ref, name in full.items() if name not in records]
        wanted = list(dict.fromkeys(full.values()))
        if unknown:
            raise ToolExecutionError(
                f"Unknown transfer references: {', '.join(unknown)}. Use the reference of a "
                "transaction record or of the alert, exactly as the records show it."
            )

        rows = []
        for reference in wanted:
            fields = records[reference]

            def value(*names, fields=fields):
                return next((fields[name][0] for name in names if name in fields), None)

            try:
                moment = datetime.fromisoformat(value("Timestamp") or "")
            except ValueError:
                moment = None
            currency = value("Payment Currency")
            paid = value("Amount Paid")
            rows.append({
                "reference": reference,
                "timestamp": value("Timestamp"),
                "_moment": moment,
                "amount_paid": f"{paid} {currency}" if paid and currency else paid,
                "payment_currency": currency,
                "amount_usd": value("amount_usd"),
                "sender": value("acct_from", "Account"),
                "receiver": value("acct_to", "Account.1"),
                "evidence_ids": {name: label for name, (_, label) in fields.items()},
            })

        dated = [row for row in rows if row["_moment"] is not None]
        dated.sort(key=lambda row: row["_moment"])
        steps = []
        for earlier, later in pairwise(dated):
            gap = (later["_moment"] - earlier["_moment"]).total_seconds()
            step = {
                "from": earlier["reference"],
                "to": later["reference"],
                "gap": "same time" if gap == 0 else _duration(gap),
            }
            # Money can only move on after it arrived: we say when the receiver pays next.
            if earlier["receiver"] and earlier["receiver"] == later["sender"]:
                step["link"] = (
                    f"{earlier['receiver']} received the earlier transfer and sent the later one."
                )
            steps.append(step)
        currencies = {row["payment_currency"] for row in rows}
        same = len(currencies) == 1 and None not in currencies
        result = {
            "in_time_order": [
                {key: v for key, v in row.items() if key != "_moment"} for row in dated
            ],
            "steps": steps,
            "same_payment_currency": same,
            "note": (
                f"All payments are in {next(iter(currencies))}."
                if same else
                "The payment currencies differ or are missing, so the amounts paid are not "
                "directly comparable. amount_usd is a converted figure."
            ),
        }
        undated = [row["reference"] for row in rows if row["_moment"] is None]
        if undated:
            result["without_timestamp"] = undated
        self.comparisons.append({"references": references, "result": result})
        return result

    def get_debate_point(self, args: dict) -> dict:
        number = args.get("finding")
        findings = self.debate.prosecution.findings
        if set(args) != {"finding"} or not isinstance(number, int) or isinstance(number, bool) \
                or not 1 <= number <= len(findings):
            raise ToolExecutionError(f"Give one finding number from 1 to {len(findings)}.")
        self._count()
        reply, rebuttal, response = (
            self.debate.defense_reply, self.debate.prosecution_rebuttal, self.debate.defense_response
        )

        def turn(name, record):
            item = next((r for r in record.replies if r.prosecution_finding == number), None) \
                if record is not None else None
            if item is None:
                return {"turn": name, "reply": None}
            return {"turn": name, "position": item.position, "claim": item.claim,
                    "evidence_ids": [self.labels[key] for key in item.evidence_ids]}

        finding = findings[number - 1]
        pending = (
            pending_findings(reply, rebuttal, self.context.evidence)
            if reply is not None and rebuttal is not None else set()
        )
        answered = {r.prosecution_finding for r in response.replies} if response else set()
        return {
            "prosecution_finding": number,
            "claim": finding.claim,
            "evidence_ids": [self.labels[key] for key in finding.evidence_ids],
            "turns": [
                turn("defense reply", reply),
                turn("prosecution rebuttal", rebuttal),
                turn("final defense response", response),
            ],
            "debate": debate_record(number, reply, rebuttal, response),
            "still_open_after_rebuttal": number in pending,
            "no_final_defense_response": number in pending - answered if response else False,
            "objection_not_rebutted": (
                number in unrebutted_objections(reply, rebuttal) if reply and rebuttal else False
            ),
        }

    def get_evidence(self, args: dict) -> dict:
        ids = args.get("ids")
        if set(args) != {"ids"} or not isinstance(ids, list) or not all(
            isinstance(value, str) for value in ids
        ) or not 1 <= len(ids) <= MAX_EVIDENCE_ITEMS:
            raise ToolExecutionError(f"Give 1 to {MAX_EVIDENCE_ITEMS} evidence IDs, such as 'E3'.")
        self._count()
        found, missing = [], []
        for key in dict.fromkeys(ids):
            item = self.by_label.get(key)
            if item is None:
                missing.append(key)
            else:
                found.append({"id": key, "source": item.source,
                              "reference": item.reference, "description": item.description})
        return {"evidence": found, "missing": missing}

    def tools(self) -> list[ChatTool]:
        references = {
            "type": "array", "items": {"type": "string"},
            "minItems": 2, "maxItems": MAX_COMPARED_TRANSFERS,
        }
        ids = {"type": "array", "items": {"type": "string"},
               "minItems": 1, "maxItems": MAX_EVIDENCE_ITEMS}
        specs = [
            ("compare_transactions",
             ("Put 2 to 6 transfers in time order. Gives the time between each pair, who paid "
              "whom, whether the receiver of one sent the next, and whether the payment "
              "currencies match. Use the transfers' references from the records."),
             {"references": references}, self.compare_transactions),
            ("get_debate_point",
             ("Read one prosecution finding and what each later turn said about it, with the "
              "evidence each side cited and whether the point stayed open."),
             {"finding": {"type": "integer", "minimum": 1}}, self.get_debate_point),
            ("get_evidence",
             "Read the full text of up to 10 evidence items by ID, such as E3.",
             {"ids": ids}, self.get_evidence),
        ]
        return [
            ChatTool(name, description, {
                "type": "object", "properties": properties,
                "required": list(properties), "additionalProperties": False,
            }, execute)
            for name, description, properties, execute in specs
        ]

    def request(self) -> str:
        """What the mediator sees when it starts checking: the findings and where they stand."""
        findings = self.debate.prosecution.findings
        return json.dumps({
            "alert_id": self.context.alert_id,
            "prosecution_findings": [
                {"prosecution_finding": n, "claim": f.claim,
                 "evidence_ids": [self.labels[key] for key in f.evidence_ids],
                 "debate": debate_record(n, self.debate.defense_reply,
                                         self.debate.prosecution_rebuttal,
                                         self.debate.defense_response)}
                for n, f in enumerate(findings, start=1)
            ],
            "transfer_references": list(self._transfers()),
        }, ensure_ascii=False)

    def gather(self) -> MediatorInvestigation:
        """Let the mediator check the debate. A failed check leaves the assessment without it."""
        if self.done:
            return self
        self.done = True
        with tracing.observation("mediator investigation") as span:
            try:
                result = run_tool_loop(
                    [{"role": "user", "content": self.request()}], self.tools(),
                    MEDIATOR_INVESTIGATION_PROMPT, cache_history=config.PROMPT_CACHING,
                )
                self.tool_log = result.tool_log
                span.update(metadata={"lookups": list(self.tool_log)})
            except (RuntimeError, ValueError) as error:
                # The assessment can still be written from the debate and the evidence. The
                # trace keeps the reason.
                self.error = type(error).__name__
                span.update(level="WARNING", status_message=f"checks stopped: {self.error}")
        return self

    def checks(self) -> dict | None:
        """The part of the checks the assessment prompt needs. None if nothing was checked."""
        if not self.tool_log and not self.error:
            return None
        return {
            "lookups": list(self.tool_log),
            "transfer_comparisons": self.comparisons,
            **({"unavailable": "The checks stopped early, so some were not made."}
               if self.error else {}),
        }
