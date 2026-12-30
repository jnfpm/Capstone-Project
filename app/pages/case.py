"""Case page: one alert's case. Opened from the Alerts page with ?alert=<row_id>.

Top: what the alert is. Left: tabs with the AI review (run only when the analyst asks)
and the evidence (no AI cost). Right: the analyst's decision.
"""

from __future__ import annotations

from html import escape

import pandas as pd
import streamlit as st

import auth
import case_view as view
from clear import config, tracing
from clear.agents.chat_agent import ToolExecutionError
from clear.tools.chat_tools import alert_case, review_document, run_review, saved_review
from clear.contracts import Evidence
from clear.decisions import DECISION_VALUES, MAX_NOTE_LENGTH, record_decision
from clear.store import STORE_ERRORS
from alerts_data import STATUS_BY_DECISION, load_alerts
from components import RISK_STYLES, STATUS_STYLES
from styles import ai_notice

REVIEW_CALLS = 30  # Upper bound of model calls for one full review, as on the Assistant page.

store = st.session_state.store  # made once per tab in main.py
st.html(view.css())

if st.button("Back to alerts", icon=":material/arrow_back:", type="tertiary"):
    st.switch_page("pages/alerts.py")

alert_param = st.query_params.get("alert", "")
if not alert_param.isdigit():
    st.warning("No alert selected. Open an alert from the Alerts page.")
    st.stop()
row_id = int(alert_param)

# ------------------------------------------------------------------ data

alerts = load_alerts()
listed = alerts[alerts["row_id"] == row_id]
summary = listed.iloc[0] if not listed.empty else None

try:
    current = store.latest_decision(row_id)
except STORE_ERRORS as error:
    current = None
    st.warning(f"Could not load the analyst decision: {error}")
status = STATUS_BY_DECISION.get(current.decision, "Pending") if current else "Pending"

case, case_error = None, None
with st.spinner("Loading the case…"):
    try:
        case = alert_case(row_id, store)
    except ToolExecutionError as error:
        case_error = str(error)

evidence = case.context.evidence if case else ()
facts = view.alert_facts(evidence, str(row_id)) if case else {}

# ------------------------------------------------------------------ header

st.title(f"Alert #{row_id}")
badges = ""
if summary is not None:
    badges += view.badge(f"{summary['risk']} risk", RISK_STYLES[summary["risk"]])
badges += view.badge(status, STATUS_STYLES[status])
st.html(f'<div class="case-head">{badges}</div>')

when = (
    pd.Timestamp(summary["timestamp"]) if summary is not None
    else case.timestamp if case else None
)
sender = facts.get("acct_from") or (summary["acct_from"] if summary is not None else "")
receiver = facts.get("acct_to") or (summary["acct_to"] if summary is not None else "")
st.html(
    '<div class="case-sub">'
    + (f"{when:%d %b %Y, %H:%M} · " if when is not None else "")
    + f"<code>{escape(str(sender))}</code> → <code>{escape(str(receiver))}</code></div>"
)

score = case.score if case else (float(summary["score"]) if summary is not None else None)
amount = facts.get("amount_usd")
route = " → ".join(part for part in (facts.get("country_from"), facts.get("country_to")) if part)
st.html(view.stat_strip([
    ("Risk score", f"{score:.2f}" if score is not None else "—"),
    ("Amount (USD)", f"${float(amount):,.2f}" if amount else "—"),
    ("Payment format", facts.get("Payment Format", "—")),
    ("Route", route or "—"),
]))

# ------------------------------------------------------------------ AI review


def show_review() -> None:
    """The debate of the agents on this alert, or the button that starts it."""
    ai_notice(
        "AI-generated review",
        "The agents' debate supports your review. It can be wrong, and it is not proof of "
        "wrongdoing. The decision is yours.",
    )
    demo_key = f"demo_review_{row_id}"
    # A complete review whose save failed: shown in this session so the AI calls are not lost.
    unsaved_key = f"unsaved_review_{row_id}"
    # Reviews are read from the store, the same ones the assistant reads, so they survive a
    # restart and a review run in either place is shown in both.
    try:
        review = saved_review(row_id, store)
    except ToolExecutionError as error:
        review = None
        st.warning(f"Could not load the saved review: {error}")
    if review is None and unsaved_key in st.session_state:
        review = st.session_state[unsaved_key]
        st.warning(str(review["warning"]))
    is_demo = review is None and demo_key in st.session_state
    if is_demo:
        # Kept apart from real reviews, so the assistant never sees made-up text.
        review = st.session_state[demo_key]
        st.warning(
            "Demo review: made-up text with real evidence citations, for testing the page. "
            "It is not an analysis of this alert."
        )
        if st.button("Clear demo review", type="tertiary", icon=":material/close:"):
            del st.session_state[demo_key]
            st.rerun()

    if review is None:
        if notice := st.session_state.pop(f"review_notice_{row_id}", None):
            st.warning(notice)
        st.write(
            f"Not run yet. The prosecution, defense and mediator agents debate this alert's "
            f"evidence. This makes up to {REVIEW_CALLS} AI model calls and can take a few minutes."
        )
        st.caption(
            "The alert's evidence is sent to the configured AI provider and recorded in our "
            "monitoring tool (Langfuse, EU) for 30 days."
        )
        if st.button("Run review", type="primary", icon=":material/gavel:", disabled=case is None):
            with st.spinner("The agents are reviewing this alert…"):
                try:
                    with tracing.request_trace(
                        "case-review", session_id=None, input={"row_id": row_id}
                    ) as trace:
                        result = run_review(row_id, store)
                        trace.update(metadata={
                            "outcome": "reviewed" if result["complete"] else "incomplete",
                            "from_saved_review": result["from_saved_review"],
                        })
                except ToolExecutionError as error:
                    st.error(f"The review could not be completed: {error}")
                else:
                    if not result["complete"]:
                        # Not saved, so after the rerun the page would look as if nothing ran.
                        stage = result["failed_stage"] or "an unknown stage"
                        st.session_state[f"review_notice_{row_id}"] = (
                            f"The last review stopped at {stage} and has no mediator "
                            "assessment, so it was not saved. Running it again makes new AI calls."
                        )
                    elif "warning" in result:
                        st.session_state[unsaved_key] = result
                    st.rerun()
                finally:
                    tracing.flush()
        if config.DEMO_REVIEW and st.button(
            "Run demo review (no AI)", icon=":material/science:", disabled=case is None
        ):
            from clear.demo_review import demo_text_generator
            from clear.service import review_alert

            try:
                # The same document as a saved review, but kept only in this session.
                st.session_state[demo_key] = review_document(row_id, review_alert(
                    row_id, store=store, text_generator=demo_text_generator()
                ))
            except (ValueError, LookupError, *STORE_ERRORS) as error:
                st.error(f"The demo review failed: {error}")
            else:
                st.rerun()
    else:
        # The review is a saved review document (clear/tools/chat_tools.py, review_document).
        # Its own cited evidence comes first; the case's evidence fills any gap.
        by_id = {item["id"]: Evidence(**item) for item in review.get("cited_evidence", [])}
        for item in case.context.evidence if case else ():
            by_id.setdefault(item.id, item)

        def labels(ids: list[str]) -> list[str]:
            return [view.evidence_label(by_id[key]) for key in ids if key in by_id]

        if reviewed_at := review.get("reviewed_at"):
            st.caption(f"Saved review · {reviewed_at} · {review.get('model', '')}")

        # Every later turn answers a numbered prosecution finding, so group them by number.
        turns: dict[int, list[tuple[str, dict]]] = {}
        for speaker, key in (
            ("Defense reply", "defense_reply"),
            ("Prosecution rebuttal", "prosecution_rebuttal"),
            ("Defense response", "defense_response"),
        ):
            for item in review.get(key, []):
                turns.setdefault(item["prosecution_finding"], []).append((speaker, item))
        verdicts = {finding["prosecution_finding"]: finding for finding in review.get("mediation", [])}

        st.html(view.debate_flow())

        # Level 1: the mediator's conclusion, one verdict per prosecution finding.
        with st.container(key="mediator_block"):  # styles: case_view.css()
            st.html(view.mediator_header([item["outcome"] for item in verdicts.values()]))
            for number, finding in enumerate(review.get("prosecution", []), start=1):
                if number > 1:
                    st.divider()
                found = verdicts.get(number)
                st.html(view.verdict(
                    number,
                    finding["claim"],
                    found["outcome"] if found else None,
                    found["assessment"] if found else "",
                    found["open_questions"] if found else [],
                    labels(found["evidence_ids"]) if found else [],
                ))
                # Level 2: how the two sides argued this finding.
                if number in turns:
                    count = len(turns[number])
                    turn_word = "turn" if count == 1 else "turns"
                    with st.expander(f"How the debate went · {count} {turn_word}"):
                        st.html("".join(
                            view.debate_turn(
                                speaker, item["position"], item["claim"],
                                labels(item["evidence_ids"]),
                            )
                            for speaker, item in turns[number]
                        ))

        # Level 3: where the debate started.
        st.html('<div class="rv-section">Opening arguments</div>')
        prosecution_column, defense_column = st.columns(2, gap="large")
        prosecution_column.html(view.opening_argument(
            "prosecution", "Prosecution", "Why this alert may be suspicious.", "P",
            [(item["claim"], labels(item["evidence_ids"]))
             for item in review.get("prosecution", [])],
        ))
        defense_column.html(view.opening_argument(
            "defense", "Defense", "Why it may be legitimate.", "D",
            [(item["claim"], labels(item["evidence_ids"])) for item in review.get("defense", [])],
        ))


# ------------------------------------------------------------------ review and evidence | decision

evidence_column, decision_column = st.columns([2.2, 1], gap="large")

with evidence_column:
    review_tab, why_tab, history_tab, law_tab = st.tabs(
        ["Agent review", "Why flagged", "History", "Regulations"]
    )
    with review_tab:
        show_review()
    if case_error:
        for tab in (why_tab, history_tab, law_tab):
            tab.error(f"The case data could not be loaded: {case_error}")
    else:
        with why_tab:
            st.caption("What pushed the model's score up. Model output, not proof of wrongdoing.")
            reasons = view.parse_reasons(case.reasons)
            if reasons:
                st.dataframe(
                    pd.DataFrame([vars(reason) for reason in reasons]),
                    hide_index=True,
                    column_config={
                        "factor": "Factor",
                        "value": "Value",
                        "contribution": st.column_config.ProgressColumn(
                            "Contribution",
                            format="%+.2f",
                            min_value=0.0,
                            max_value=max(abs(reason.contribution) for reason in reasons),
                        ),
                    },
                )
            else:
                st.info("The model gave no explanation for this alert.")

        with history_tab:
            note = view.history_note(evidence)
            table = view.history_table(evidence)
            if table.empty and "not retrieved" in note:
                st.info(
                    "The transaction history isn't available here, because the transaction "
                    "database isn't connected."
                )
                st.caption(note)
            elif table.empty:
                st.info(note or "No related transactions were found.")
            else:
                st.caption(f"The first row is this alert's own transfer. {note}")
                st.dataframe(table, hide_index=True)

        with law_tab:
            st.caption(
                "Passages found by keyword search in EU AML law. Check that they apply: "
                "this is not legal advice."
            )
            passages = view.regulations(evidence)
            if not passages:
                st.info("No matching legal passages were found.")
            for passage in passages:
                with st.expander(f"{passage.title} · {passage.article}"):
                    st.write(passage.text)
                    st.caption(passage.detail)
                    if passage.url:
                        st.markdown(f"[Open the official text ↗]({passage.url})")

with decision_column, st.container(key="decision_panel"):  # styled in case_view.css()
    st.subheader("Analyst decision")
    if current:
        st.markdown(f"**Current:** {view.DECISION_LABELS.get(current.decision, current.decision)}")
        st.caption(
            f"Saved {current.recorded_at} by {current.analyst_label}"
            + (f" · “{current.note}”" if current.note else "")
        )
    else:
        st.markdown("**Current:** none yet")
    analyst = auth.current_analyst()  # main.py shows this page only to a signed-in analyst
    st.caption(f"Deciding as **{analyst}**")

    choice = st.radio(
        "Your decision",
        DECISION_VALUES,
        index=None,
        format_func=lambda value: view.DECISION_LABELS.get(value, value),
        key=f"decision_choice_{row_id}",
    )
    note = st.text_area("Note", max_chars=MAX_NOTE_LENGTH, key=f"decision_note_{row_id}")
    if current:
        st.caption("Saving replaces the current decision. The earlier one stays in the history.")
    if st.button(
        "Replace decision" if current else "Save decision",
        type="primary",
        disabled=choice is None,
        width="stretch",
    ):
        try:
            record_decision(row_id, choice, note, store, analyst=analyst)
        except (ValueError, *STORE_ERRORS) as error:
            st.error(f"The decision was not saved: {error}")
        else:
            st.session_state.case_saved_message = (
                f"Decision saved: {view.DECISION_LABELS.get(choice, choice)}."
            )
            st.rerun()
    if message := st.session_state.pop("case_saved_message", None):
        st.success(message)

    st.divider()
    if st.button("Ask the assistant about this alert", icon=":material/forum:", width="stretch"):
        st.session_state.assistant_alert_request = row_id
        st.switch_page("pages/assistant.py")

