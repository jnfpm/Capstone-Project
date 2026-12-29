"""Read-only investigation tools. Each reviewer gets a fresh evidence record."""

import json
from dataclasses import replace
from datetime import datetime

from agents import config
from agents.case_context import CaseContext, compact_records
from agents.chat_agent import ChatTool, ToolExecutionError, run_tool_loop
from agents.contracts import AgentName, Evidence
from agents.prompts import LEGAL_QUERY_ADVICE, investigation_prompt
from agents.regulation_retriever import retrieve_regulations
from agents.store import STORE_ERRORS


def merge_evidence(*groups):
    """The same fact may be found twice. Never let an ID change its meaning."""
    facts = {}
    for group in groups:
        for item in group:
            if facts.setdefault(item.id, item) != item:
                raise ValueError(f"Conflicting evidence for {item.id}")
    return tuple(facts.values())


class Investigation:
    """Keep the original case separate from the facts this reviewer has seen."""

    def __init__(self, context: CaseContext):
        self.context = context
        self.seen = tuple(
            e
            for e in context.evidence
            if (e.source == "case_record" and e.reference == f"alert {context.alert_id}")
            or (e.source == "model_output" and e.description == "Model output alert: True")
        )
        self.calls = []
        self.remaining = 8  # Maximum lookup attempts per reviewer.
        self.cache = {}  # Reuse results only within this investigation.

    def _search(self, query):
        # The date comes from the original alert, never from the model.
        timestamp = next(
            (
                e.description.removeprefix("Timestamp: ")
                for e in self.context.evidence
                if e.reference == f"alert {self.context.alert_id}"
                and e.description.startswith("Timestamp: ")
            ),
            None,
        )
        if not timestamp:
            raise ToolExecutionError("No alert date available for a dated search.")
        result = retrieve_regulations(query, case_date=datetime.fromisoformat(timestamp).date())
        return tuple(Evidence(**p.as_evidence()) for p in result.passages), result.coverage_note

    def _lookup(self, name, query):
        if name == "get_extended_history":
            if self.context.older_history is None:
                raise ToolExecutionError("Older history unavailable for this case.")
            return self.context.older_history(), "Seven days to 48 hours before the alert."
        if name == "search_regulations":
            return self._search(query)
        sources = {
            "get_alert_details": "case_record",
            "get_transaction_history": "transaction",
            "get_model_explanation": "model_output",
            "get_regulations": "regulation",
        }
        items = tuple(
            e
            for e in self.context.evidence
            if e.source == sources[name]
            or (
                name == "get_transaction_history"
                and e.id == f"history-{self.context.alert_id}-coverage"
            )
        )
        return (
            items,
            "Only the records supplied with this case. Missing data is not proof of absence.",
        )

    def _records(self, items):
        # New facts are appended to seen, so an earlier label never changes.
        labels = {item.id: f"E{i}" for i, item in enumerate(self.seen, 1)}
        return compact_records(items, labels)

    def _read(self, name, args):
        # One round can contain several requests, so also bound individual lookups.
        if self.remaining == 0:
            raise ToolExecutionError("Investigation lookup limit reached.")
        self.remaining -= 1
        query = args.get("query", "")
        if name == "search_regulations":
            if (
                set(args) != {"query"}
                or not isinstance(query, str)
                or not 1 <= len(query.strip()) <= 300
            ):
                raise ToolExecutionError("Provide one search query of 1 to 300 characters.")
        elif args:
            raise ToolExecutionError("This lookup takes no arguments.")
        key = (name, query.strip())
        if key not in self.cache:
            try:
                self.cache[key] = self._lookup(*key)
            except (*STORE_ERRORS, LookupError, ValueError) as error:
                raise ToolExecutionError("Source unavailable or invalid for this case.") from error
        items, note = self.cache[key]
        merge_evidence(self.context.evidence, items)
        self.seen = merge_evidence(self.seen, items)
        self.calls.append({"tool": name, "query": query, "ids": [e.id for e in items]})
        return {"coverage": note, "evidence": self._records(items)}

    def tools(self):
        descriptions = {
            "get_alert_details": "Read alert fields, case documents and coverage notes.",
            "get_transaction_history": "Read supplied transfers, including the target if present.",
            "get_model_explanation": "Read model score and reasons. These are signals only.",
            "get_regulations": "Read original legal passages selected for this alert.",
            "get_extended_history": "Read up to 20 older transfers for either alert account, from 7 days to 48 hours before it.",
            "search_regulations": "Search the local legal corpus for a specific issue at the alert date. "
            + LEGAL_QUERY_ADVICE,
        }
        tools = []
        for name, description in descriptions.items():
            properties = {"query": {"type": "string"}} if name == "search_regulations" else {}
            schema = {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            }
            tools.append(
                ChatTool(name, description, schema, lambda args, n=name: self._read(n, args))
            )
        return tools

    def gather(self, role: AgentName):
        # Discard the model's closing text. Only source records can enter the report.
        request = json.dumps(
            {"alert_id": self.context.alert_id, "records": self._records(self.seen)}
        )
        run_tool_loop(
            [{"role": "user", "content": request}], self.tools(), investigation_prompt(role),
            cache_history=config.PROMPT_CACHING,
        )
        return self.seen


def combined_context(context, *reviews):
    """Share discoveries only after both independent reports are complete."""
    facts = merge_evidence(context.evidence, *(review.seen for review in reviews))
    return context if facts == context.evidence else replace(context, evidence=facts)
