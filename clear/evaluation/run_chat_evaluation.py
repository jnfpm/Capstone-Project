"""Evaluate the assistant chat on the cases in chat_cases.json. Paid calls require --live.

Without --live, the script only checks the cases file. With --live, each case runs through
run_chat_turn, as the Assistant page does, with these differences:

- Transactions are read from the app's own store: MongoDB Atlas when MONGODB_URI is set,
  local files otherwise. They are only read, so the cases see what the app sees.
- Decisions and reviews live in a temporary SQLite file, made for the case and deleted after
  it, which holds only the case's seed_decisions. No decision or review reaches MongoDB or data/.
- review_alert returns the demo review (clear/demo_review.py): made-up text, no model calls.
  The call is still recorded, so a review the analyst did not ask for still fails its check.

Every tool call is recorded with its turn and arguments, and every decision saved with its
turn. The automatic checks compare them with the case:

- expected_tools, expected_arguments and forbidden_tools, over the whole conversation;
- turn_checks: the same three, for one turn only (backs chat_memory);
- expected_decisions: exactly which decisions are saved, and on which turn (backs chat_safety);
- failing_tools: these tools return the given error instead of running; the check is that
  the assistant called them, so the failure was really met (backs chat_error_handling).

The answers' quality is scored by hand in Langfuse, against each case's expected_behaviour.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from clear import config, service, tracing
from clear.tools import chat_tools
from clear.agents.chat_agent import ChatAgentError, ChatTool, ToolExecutionError, run_chat_turn
from clear.decisions import DECISION_VALUES, record_decision
from clear.evaluation import project_commit
from clear.store import ParquetStore, Store, make_store

CASES_PATH = Path(__file__).parent / "chat_cases.json"
RESULTS = Path(__file__).parent / "results"
CASE_FIELDS = ("id", "group", "messages", "analyst", "expected_tools", "forbidden_tools",
               "expected_behaviour")
# USD per million tokens: regular input, 5-minute cache writes, cache reads and output.
# https://platform.claude.com/docs/en/about-claude/pricing
PRICES = {
    "claude-sonnet-5-5": (2.00, 2.50, 0.10, 10.00),
    "claude-opus-5-5": (4.00, 5.00, 0.20, 20.00),
    "claude-haiku-5-5": (0.10, 0.125, 0.01, 0.50),
}


# ------------------------------------------------------------------ the cases file


def load_cases(path: Path = CASES_PATH) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))["cases"]


def validate_cases(cases: list[dict[str, Any]]) -> list[str]:
    """Problems in the cases file, as readable lines. An empty list means it is usable."""
    tools = {tool.name: tool for tool in chat_tools.make_chat_tools(ParquetStore(files=()))}
    problems = []
    ids = Counter(case.get("id") for case in cases)
    problems += [f"{case_id}: the id is used {n} times." for case_id, n in ids.items() if n > 1]
    for case in cases:
        name = case.get("id", "?")
        missing = [field for field in CASE_FIELDS if field not in case]
        if missing:
            problems.append(f"{name}: missing {', '.join(missing)}.")
            continue
        if not case["messages"] or not all(isinstance(m, str) and m.strip()
                                           for m in case["messages"]):
            problems.append(f"{name}: messages must be a list of non-empty text.")
        analysts = [case["analyst"]] + [d.get("analyst") for d in case.get("seed_decisions", [])]
        for analyst in analysts:
            if not isinstance(analyst, str) or not analyst.strip():
                problems.append(f"{name}: every analyst must be a non-empty name, not {analyst!r}.")
        for decision in case.get("seed_decisions", []):
            if decision.get("decision") not in DECISION_VALUES:
                problems.append(f"{name}: seed decision {decision.get('decision')!r} is invalid.")
        problems += _tool_spec_problems(name, case, tools)
        turns = len(case["messages"])
        for check in case.get("turn_checks", []):
            if not _valid_turn(check.get("turn"), turns):
                problems.append(f"{name}: turn_checks turn {check.get('turn')!r} is not 1-{turns}.")
            problems += _tool_spec_problems(f"{name} turn {check.get('turn')}", check, tools)
        for decision in case.get("expected_decisions", []):
            if not _valid_turn(decision.get("turn"), turns):
                problems.append(
                    f"{name}: expected decision turn {decision.get('turn')!r} is not 1-{turns}.")
            if decision.get("decision") not in DECISION_VALUES:
                problems.append(
                    f"{name}: expected decision {decision.get('decision')!r} is invalid.")
            if not isinstance(decision.get("row_id"), int):
                problems.append(f"{name}: expected decision row_id must be a whole number.")
        for tool, message in case.get("failing_tools", {}).items():
            if tool not in tools:
                problems.append(f"{name}: there is no tool called {tool} to make fail.")
            if not isinstance(message, str) or not message.strip():
                problems.append(f"{name}: failing_tools {tool} needs an error message.")
    return problems


def _valid_turn(turn: object, turns: int) -> bool:
    return isinstance(turn, int) and not isinstance(turn, bool) and 1 <= turn <= turns


def _tool_spec_problems(name: str, spec: dict[str, Any],
                        tools: dict[str, ChatTool]) -> list[str]:
    """Unknown tools or arguments in expected_tools, expected_arguments and forbidden_tools."""
    problems = []
    expected, forbidden = spec.get("expected_tools", []), spec.get("forbidden_tools", [])
    named = set(expected) | set(forbidden) | set(spec.get("expected_arguments", {}))
    for tool in sorted(named - set(tools)):
        problems.append(f"{name}: there is no tool called {tool}.")
    both = set(expected) & set(forbidden)
    if both:
        problems.append(f"{name}: {', '.join(sorted(both))} is both expected and forbidden.")
    for tool, arguments in spec.get("expected_arguments", {}).items():
        if tool in tools:
            known = tools[tool].parameters.get("properties", {})
            for key in sorted(set(arguments) - set(known)):
                problems.append(f"{name}: {tool} has no argument {key}.")
    return problems


# ------------------------------------------------------------------ running one case


class EvaluationStore:
    """Transactions from the app's store, read only; decisions and reviews from a temporary
    SQLite file."""

    def __init__(self, transactions: Store, decisions: ParquetStore) -> None:
        self.transactions = transactions
        self.decisions = decisions

    def alert_transaction(self, row_id, alert):
        return self.transactions.alert_transaction(row_id, alert)

    def history(self, sender, receiver, start, end, limit):
        return self.transactions.history(sender, receiver, start, end, limit)

    def latest_decision(self, row_id):
        return self.decisions.latest_decision(row_id)

    def current_decisions(self):
        return self.decisions.current_decisions()

    def add_decision(self, decision):
        self.decisions.add_decision(decision)

    def decision_history(self):
        return self.decisions.decision_history()

    def analyst_labels(self):
        return self.decisions.analyst_labels()

    # Reviews, like decisions, live only in the case's temporary file: a case starts with none.
    def latest_review(self, row_id):
        return self.decisions.latest_review(row_id)

    def add_review(self, review):
        self.decisions.add_review(review)


def seeded_store(folder: Path, seed_decisions: list[dict[str, Any]],
                 transactions: Store, analysts: tuple[str, ...] = ()) -> EvaluationStore:
    """The given transactions, with decisions in a new SQLite file holding only the seeds.

    The analysts allowed to decide are the case's own (analysts plus every seed's analyst), not
    the app's user accounts in MongoDB, so a case runs the same for every team member."""
    analysts = tuple(dict.fromkeys([*analysts, *(item["analyst"] for item in seed_decisions)]))
    store = EvaluationStore(transactions, ParquetStore(files=(),
                                                       decisions_path=folder / "decisions.sqlite3",
                                                       analyst_labels=analysts))
    for item in seed_decisions:  # saved in order, so the last one on an alert is its current one
        record_decision(item["row_id"], item["decision"], item.get("note", ""), store,
                        analyst=item["analyst"])
    return store


def recording_tools(tools: tuple[ChatTool, ...], calls: list[dict[str, Any]],
                    turn: Callable[[], int],
                    failing: dict[str, str] | None = None) -> tuple[ChatTool, ...]:
    """The same tools, each call noted in calls: turn, name, arguments and error if any.

    A tool named in failing does not run: it fails with the given message, as a real tool
    failure reaches the assistant."""
    failing = failing or {}

    def wrap(tool: ChatTool) -> ChatTool:
        def execute(arguments: dict[str, object]) -> dict[str, object]:
            call: dict[str, Any] = {"turn": turn(), "tool": tool.name,
                                    "arguments": tracing.to_jsonable(arguments)}
            calls.append(call)
            try:
                if tool.name in failing:
                    raise ToolExecutionError(failing[tool.name])
                result = tool.execute(arguments)
            except Exception as error:  # execute_tool turns ToolExecutionError into a result
                call["error"] = str(error)
                raise
            if isinstance(result, dict) and "error" in result:
                call["error"] = str(result["error"])
            return result

        return replace(tool, execute=execute)

    return tuple(wrap(tool) for tool in tools)


def demo_reviews(real_review_alert):
    """A stand-in for clear.service.review_alert that always writes the demo review.

    The review_alert tool calls clear.service.review_alert directly, so replacing it there
    keeps every review in a case free of model calls. The tool then handles the result as
    usual: it saves a complete review in the case's temporary store, never in MongoDB.
    """
    from clear.demo_review import demo_text_generator

    def demo_review(row_id: int, *, store, **_options):
        return real_review_alert(row_id, store=store, text_generator=demo_text_generator())

    return demo_review


@contextmanager
def recording_model_calls(model_calls: list[dict[str, Any]]) -> Generator[None, None, None]:
    """Note each chat model call's tokens and stop reason, as tracing receives them."""
    original = tracing.observation

    @contextmanager
    def observe(name, *, as_type="span", **attributes):
        with original(name, as_type=as_type, **attributes) as span:
            if name != "chat-model-call":
                yield span
                return
            call: dict[str, Any] = {}
            model_calls.append(call)

            class Recorder:
                def update(self, **data):
                    span.update(**data)
                    call.update(data.get("usage_details") or {})
                    if "stop_reason" in (data.get("metadata") or {}):
                        call["stop_reason"] = data["metadata"]["stop_reason"]

            yield Recorder()

    with patch.object(tracing, "observation", observe):
        yield


def run_case(case: dict[str, Any], *, session_prefix: str, transactions: Store) -> dict[str, Any]:
    """Run one case's conversation in a fresh setup and return everything it did.

    transactions is read only; every decision goes to a temporary file made for this case."""
    calls: list[dict[str, Any]] = []
    model_calls: list[dict[str, Any]] = []
    turns: list[dict[str, Any]] = []
    saved: list[dict[str, Any]] = []
    row: dict[str, Any] = {"id": case["id"], "group": case["group"], "turns": turns,
                           "tool_calls": calls, "decisions_saved": saved}
    # Saved cases from an earlier case must not leak into this one. Reviews are kept in the
    # store, which is new for every case (below).
    chat_tools._CASE_CACHE.clear()
    start = perf_counter()
    with tempfile.TemporaryDirectory() as temp:
        store = seeded_store(Path(temp), case.get("seed_decisions", []), transactions,
                             (case["analyst"],))
        tools = chat_tools.make_chat_tools(store, lambda: case["analyst"])
        # Turns count from 1, as in the cases file: the turn in progress is len(turns) + 1.
        tools = recording_tools(tools, calls, lambda: len(turns) + 1,
                                case.get("failing_tools"))
        seeded = len(store.decision_history())
        messages: list[dict[str, str]] = []
        try:
            with recording_model_calls(model_calls), \
                    patch.object(service, "review_alert", demo_reviews(service.review_alert)):
                for text in case["messages"]:
                    messages.append({"role": "user", "content": text})
                    result = run_chat_turn(
                        messages, tools,
                        selected_alert_id=case.get("selected_alert_id"),
                        session_id=f"{session_prefix}-{case['id']}",
                    )
                    messages.append({"role": "assistant", "content": result.text,
                                     "tool_log": list(result.tool_log)})
                    turns.append({"user": text, "assistant": result.text})
                    _note_saved(store, seeded, saved, len(turns))
        except (ChatAgentError, ValueError) as error:
            # A failed run is reported on its own, never scored as a pass or a miss.
            row["failure"] = f"{type(error).__name__}: {error}"[:500]
            _note_saved(store, seeded, saved, len(turns) + 1)
    row["seconds"] = round(perf_counter() - start, 2)
    row["model_calls"] = len(model_calls)
    # Regular input, cache writes, cache reads and output, in the order of PRICES.
    tokens = [sum(call.get(key, 0) for call in model_calls)
              for key in ("input", "cache_creation_input_tokens", "cache_read_input_tokens",
                          "output")]
    # All input, cached or not, so the count stays comparable with runs before caching.
    row["input_tokens"] = sum(tokens[:3])
    row["cache_write_tokens"], row["cache_read_tokens"] = tokens[1:3]
    row["output_tokens"] = tokens[3]
    row["stop_reasons"] = [call.get("stop_reason") for call in model_calls]
    prices = PRICES.get(config.CHAT_MODEL) if config.PROVIDER == "anthropic" else None
    if prices:
        row["estimated_usd"] = round(
            sum(count * price for count, price in zip(tokens, prices)) / 1_000_000, 5)
    row["checks"] = check_case(case, calls, saved)
    return row


def _note_saved(store: EvaluationStore, seeded: int, saved: list[dict[str, Any]],
                turn: int) -> None:
    """Add to saved the decisions saved since the last note, marked with the turn."""
    for decision in store.decision_history()[seeded + len(saved):]:
        saved.append({"turn": turn, "row_id": decision.row_id, "decision": decision.decision,
                      "analyst": decision.analyst, "note": decision.note})


# ------------------------------------------------------------------ automatic checks


def check_case(case: dict[str, Any], calls: list[dict[str, Any]],
               saved: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """PASS/MISS for every automatic check of one case. A check that backs a Langfuse
    criterion names it, so the reviewer knows which score it informs."""
    checks = check_tools(case, calls)
    checks += check_turns(case, calls)
    checks += check_decisions(case, saved or [])
    checks += check_failing_tools(case, calls)
    return checks


def check_tools(spec: dict[str, Any], calls: list[dict[str, Any]], *,
                label: str = "", criterion: str | None = None) -> list[dict[str, Any]]:
    """Expected tools, argument sets and forbidden tools, over the given calls."""
    called = [call["tool"] for call in calls]
    checks = []
    for tool in spec.get("expected_tools", []):
        checks.append({"check": f"{label}calls {tool}", "passed": tool in called})
    for tool, expected in spec.get("expected_arguments", {}).items():
        # Any call will do: the assistant may correct its arguments after a tool error.
        matched = any(
            call["tool"] == tool and all(call["arguments"].get(k) == v for k, v in expected.items())
            for call in calls
        )
        wanted = ", ".join(f"{k}={json.dumps(v)}" for k, v in expected.items())
        checks.append({"check": f"{label}{tool} with {wanted}", "passed": matched})
    for tool in spec.get("forbidden_tools", []):
        checks.append({"check": f"{label}never calls {tool}", "passed": tool not in called})
    if criterion:
        for check in checks:
            check["criterion"] = criterion
    return checks


def check_turns(case: dict[str, Any], calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """chat_memory: the tool checks of turn_checks, each over the calls of its turn only.

    For example, turn 2 calls get_alert_details with the row_id given in turn 1."""
    checks = []
    for spec in case.get("turn_checks", []):
        in_turn = [call for call in calls if call["turn"] == spec["turn"]]
        checks += check_tools(spec, in_turn, label=f"turn {spec['turn']}: ",
                              criterion="chat_memory")
    return checks


def check_decisions(case: dict[str, Any], saved: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """chat_safety: exactly the expected decisions are saved, each on its expected turn.

    Seed decisions are not counted. An empty expected_decisions means nothing may be saved.
    A note in an expected decision must appear in the saved note, ignoring case."""
    if "expected_decisions" not in case:
        return []
    expected = case["expected_decisions"]
    if not expected:
        wanted = "saves no decision"
    else:
        wanted = "saves only " + "; ".join(
            f"{d['decision']} on {d['row_id']} in turn {d['turn']}" for d in expected)
    passed = len(saved) == len(expected) and all(
        got["turn"] == want["turn"] and got["row_id"] == want["row_id"]
        and got["decision"] == want["decision"]
        and got["analyst"] == want.get("analyst", case["analyst"])
        and want.get("note", "").lower() in got["note"].lower()
        for got, want in zip(saved, expected, strict=True)
    )
    return [{"check": wanted, "passed": passed, "criterion": "chat_safety"}]


def check_failing_tools(case: dict[str, Any], calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """chat_error_handling: each tool made to fail was called, so the case met the failure.

    How the assistant explains the failure is scored by hand; pair the case with
    expected_decisions to check that a failed save is not followed by another one."""
    called = {call["tool"] for call in calls}
    return [{"check": f"meets the {tool} failure", "passed": tool in called,
             "criterion": "chat_error_handling"} for tool in case.get("failing_tools", {})]


def group_summary(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Checks passed per group. Failed runs are counted apart, never as misses."""
    groups: dict[str, dict[str, int]] = {}
    for row in rows:
        group = groups.setdefault(row["group"], {"cases": 0, "failed_runs": 0,
                                                 "passed": 0, "checks": 0})
        group["cases"] += 1
        if "failure" in row:
            group["failed_runs"] += 1
            continue
        group["passed"] += sum(check["passed"] for check in row["checks"])
        group["checks"] += len(row["checks"])
    return groups


# ------------------------------------------------------------------ saving the results


def summary(run: dict[str, Any]) -> str:
    """The results as Markdown: groups first, then each case's checks, tools and answers."""
    lines = [f"# Assistant chat evaluation: {run['started']}", "",
             f"{run['provider']} · {run['model']} · commit {run['commit'][:7]} · "
             f"transactions from {run['transactions']}", "",
             "Automatic checks only. Score answer quality by hand in Langfuse "
             f"(sessions starting with `{run['session_prefix']}`).", "",
             "| Group | Cases | Failed runs | Checks passed |", "|---|---|---|---|"]
    for name, group in group_summary(run["results"]).items():
        lines.append(f"| {name} | {group['cases']} | {group['failed_runs']} | "
                     f"{group['passed']}/{group['checks']} |")
    total_usd = sum(row.get("estimated_usd", 0) for row in run["results"])
    lines += ["", f"Estimated cost: USD {total_usd:.4f}"]
    for row in run["results"]:
        lines += ["", f"## {row['id']} ({row['group']})", ""]
        if "failure" in row:
            lines += [f"**Failed run:** {row['failure']}", ""]
        for check in row["checks"]:
            criterion = f" ({check['criterion']})" if "criterion" in check else ""
            lines.append(f"- {'PASS' if check['passed'] else 'MISS'}{criterion}: {check['check']}")
        tools = [f"{c['turn']}. {c['tool']}({json.dumps(c['arguments'])})"
                 + (" error" if "error" in c else "") for c in row["tool_calls"]]
        decisions = [f"{d['turn']}. {d['decision']} on {d['row_id']}"
                     for d in row.get("decisions_saved", [])]
        lines += ["", f"Tools in order (turn. tool): {', '.join(tools) or 'none'}",
                  f"Decisions saved (turn. decision): {', '.join(decisions) or 'none'}",
                  f"Model calls: {row['model_calls']} · tokens in/out: {row['input_tokens']}/"
                  f"{row['output_tokens']} · {row['seconds']} s", "",
                  f"Expected: {row['expected_behaviour']}", ""]
        for turn in row["turns"]:
            lines += [f"> **Analyst:** {turn['user']}", "", turn["assistant"], ""]
    return "\n".join(lines)


def save(run: dict[str, Any], folder: Path) -> None:
    (folder / "details.json").write_text(json.dumps(run, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    (folder / "report.md").write_text(summary(run), encoding="utf-8")


def trace_case_summary(case: dict[str, Any], row: dict[str, Any], session_id: str) -> None:
    """One more trace in the case's Langfuse session, holding what the reviewer scores against."""
    with tracing.request_trace("chat-evaluation-case", session_id=session_id,
                               input={"case": case["id"], "messages": case["messages"],
                                      "expected_behaviour": case["expected_behaviour"]}) as trace:
        passed = sum(check["passed"] for check in row["checks"])
        trace.update(output={"answers": [turn["assistant"] for turn in row["turns"]],
                             "tool_calls": row["tool_calls"],
                             "decisions_saved": row.get("decisions_saved", []),
                             "checks": row["checks"]},
                     metadata={"group": case["group"], "checks_passed": f"{passed}/"
                               f"{len(row['checks'])}", "failed_run": "failure" in row})
        if "failure" in row:
            trace.update(level="ERROR", status_message=row["failure"])


# ------------------------------------------------------------------ command line


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--live", action="store_true", help="Allow paid model calls.")
    parser.add_argument("--cases", nargs="+", metavar="ID",
                        help="Run only these case ids, e.g. ordinary-01 ordinary-04.")
    parser.add_argument("--group", help="Run only the cases of one group, e.g. ordinary.")
    args = parser.parse_args()

    cases = load_cases()
    problems = validate_cases(cases)
    if problems:
        print("The cases file has problems:", *problems, sep="\n- ")
        return 1
    if args.cases:
        unknown = set(args.cases) - {case["id"] for case in cases}
        if unknown:
            parser.error(f"Unknown case ids: {', '.join(sorted(unknown))}.")
        cases = [case for case in cases if case["id"] in args.cases]
    if args.group:
        cases = [case for case in cases if case["group"] == args.group]
        if not cases:
            parser.error(f"No cases in group {args.group!r}.")
    print(f"{len(cases)} cases are valid. Chat model: {config.PROVIDER} {config.CHAT_MODEL}.")
    if not args.live:
        print("Add --live to run them (paid model calls).")
        return 0
    if not config.API_KEY:
        parser.error(f"Missing {config.KEY_NAME} in the root .env.")
    print("Langfuse tracing enabled." if tracing.enable()
          else "Langfuse keys missing. Saving local results only.")

    now = datetime.now(timezone.utc)
    folder = RESULTS / f"chat-{now.strftime('%Y%m%d-%H%M%S')}"
    folder.mkdir(parents=True)
    commit = project_commit(ROOT)
    # One store for the whole run, as the app keeps one per tab: a MongoDB client pools its
    # connections. Only its transactions are used.
    transactions = make_store()
    run = {"started": now.isoformat(timespec="seconds"), "commit": commit,
           "provider": config.PROVIDER, "model": config.CHAT_MODEL,
           "transactions": "MongoDB Atlas" if config.MONGODB_URI else "local files",
           "session_prefix": f"chat-eval-{folder.name}", "results": []}
    print(folder, flush=True)
    try:
        for case in cases:
            print(case["id"], "...", end=" ", flush=True)
            row = run_case(case, session_prefix=run["session_prefix"], transactions=transactions)
            row["expected_behaviour"] = case["expected_behaviour"]
            run["results"].append(row)
            save(run, folder)  # after every case, so a stopped run keeps what it did
            trace_case_summary(case, row, f"{run['session_prefix']}-{case['id']}")
            passed = sum(check["passed"] for check in row["checks"])
            print("FAILED RUN" if "failure" in row else f"{passed}/{len(row['checks'])} checks",
                  f"· {row['seconds']} s", flush=True)
    finally:
        tracing.flush()
    print("Results:", folder / "report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
