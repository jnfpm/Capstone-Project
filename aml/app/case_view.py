"""Turn one alert's case evidence into what the case page shows.

Pure helpers: no Streamlit calls except css(), so the page file stays about layout.
The evidence comes from agents.case_context: each fact is one Evidence item whose
description reads "Field: value".
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from html import escape

import pandas as pd

from agents.contracts import Evidence
from styles import (
    BACKGROUND,
    BORDER,
    CHARCOAL,
    LAVENDER,
    LAVENDER_TINT,
    PANEL,
    ROLE_COLORS,
    SECONDARY_TEXT,
    VERDICT_COLORS,
    VIOLET,
)

# Plain-language names for the model's features. Unknown features keep their own name.
FEATURE_LABELS = {
    "payment_format": "Payment format",
    "pair_prev_48h": "Transfers between these two accounts in the previous 48 h",
    "log_amount_usd": "Amount (log of USD)",
    "cross_border": "Cross-border transfer",
    "country_from": "Sender country",
    "country_to": "Receiver country",
}
DECISION_LABELS = {
    "escalate": "Escalate",
    "dismiss": "Dismiss",
    "needs_more_info": "Needs more info",
}
OUTCOME_LABELS = {
    "supported": "Supported",
    "partially_supported": "Partly supported",
    "not_supported": "Not supported",
    "inconclusive": "Inconclusive",
}
POSITION_LABELS = {
    "agree": "Agrees",
    "qualify": "Qualifies",
    "disagree": "Disagrees",
    "maintain": "Maintains",
    "revise": "Revises",
    "withdraw": "Withdraws",
}
HISTORY_COLUMNS = {
    "Timestamp": "Time",
    "acct_from": "From",
    "acct_to": "To",
    "Amount Paid": "Amount paid",
    "Payment Currency": "Currency",
    "Payment Format": "Format",
    "country_from": "From country",
    "country_to": "To country",
}

# Long decimals in evidence text ("3182.6686188024414") are shown rounded to 2 places.
_LONG_DECIMAL = re.compile(r"\d+\.\d{3,}")

# "payment_format=ACH (+3.30)" -> feature, value, contribution.
_REASON = re.compile(r"\s*([^,=]+?)=(.*?)\s*\(([+-]?\d+(?:\.\d+)?)\)")


@dataclass(frozen=True)
class Reason:
    factor: str
    value: str
    contribution: float


@dataclass(frozen=True)
class Passage:
    title: str
    article: str
    detail: str
    url: str
    text: str


def _field_and_value(description: str) -> tuple[str, str]:
    field, _, value = description.partition(": ")
    return field, value


def parse_reasons(reasons: Iterable[str]) -> list[Reason]:
    """Split the model's explanation into one row per factor, strongest first."""
    parsed = [
        Reason(
            factor=FEATURE_LABELS.get(match[1].strip(), match[1].strip().replace("_", " ")),
            value=match[2].strip(),
            contribution=float(match[3]),
        )
        for text in reasons
        for match in _REASON.finditer(text)
    ]
    return sorted(parsed, key=lambda reason: abs(reason.contribution), reverse=True)


def alert_facts(evidence: Sequence[Evidence], alert_id: str) -> dict[str, str]:
    """The alert's own fields (Timestamp, acct_from, amount_usd, ...) by name."""
    return dict(
        _field_and_value(item.description)
        for item in evidence
        if item.source == "case_record" and item.reference == f"alert {alert_id}"
    )


def history_note(evidence: Sequence[Evidence]) -> str:
    """What the history lookup covered, or why it found nothing."""
    return next(
        (item.description for item in evidence if item.id.startswith("history-")), ""
    )


def history_table(evidence: Sequence[Evidence]) -> pd.DataFrame:
    """One row per transaction, newest first. The first row is the alert's own transfer."""
    rows: dict[str, dict[str, str]] = {}
    for item in evidence:
        if item.source == "transaction":
            field, value = _field_and_value(item.description)
            rows.setdefault(item.reference, {})[field] = value
    table = pd.DataFrame(rows.values())
    if table.empty:
        return table
    columns = [column for column in HISTORY_COLUMNS if column in table.columns]
    return table[columns].rename(columns=HISTORY_COLUMNS)


def regulations(evidence: Sequence[Evidence]) -> list[Passage]:
    """The law excerpts matched to this alert, with their source details."""
    passages = []
    for item in evidence:
        if item.source != "regulation":
            continue
        # reference: "title; article; version ...; applies: ...; case-date status: ...; url"
        parts = [part.strip() for part in item.reference.split(";")]
        title, article = (parts + ["", ""])[:2]
        url = parts[-1] if parts and parts[-1].startswith("http") else ""
        detail = "; ".join(parts[2:-1] if url else parts[2:])
        passages.append(Passage(title, article, detail, url, item.description))
    return passages


def evidence_label(item: Evidence, limit: int = 110) -> str:
    """A short, readable name for a cited piece of evidence."""
    if item.source == "regulation":
        title, _, rest = item.reference.partition(";")
        article = rest.split(";")[0].strip()
        text = f"{title.strip()}, {article}" if article else title.strip()
    elif item.source == "transaction":
        text = f"Transaction · {item.description}"
    else:
        text = item.description
    text = _LONG_DECIMAL.sub(lambda number: f"{float(number[0]):,.2f}", text)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def badge(text: str, colors: tuple[str, str]) -> str:
    color, background = colors
    return (
        f'<span class="case-badge" style="color:{color};background:{background}">'
        f"{escape(text)}</span>"
    )


def outcome_badge(outcome: str) -> str:
    color = VERDICT_COLORS.get(outcome, SECONDARY_TEXT)
    return badge(OUTCOME_LABELS.get(outcome, outcome), (color, "#FFFFFF"))


def stat_strip(stats: Iterable[tuple[str, str]]) -> str:
    """A row of small label/value chips: the alert's key numbers at a glance."""
    chips = "".join(
        f'<div class="case-stat"><span>{escape(label)}</span><b>{escape(value)}</b></div>'
        for label, value in stats
    )
    return f'<div class="case-stats">{chips}</div>'


# ------------------------------------------------------------------ review (agents' debate)

# Who speaks in each later turn of the debate.
SPEAKER_ROLES = {
    "Defense reply": "defense",
    "Prosecution rebuttal": "prosecution",
    "Defense response": "defense",
}
_FLOW = (
    ("prosecution", "Prosecution", "argues"),
    ("defense", "Defense", "replies"),
    ("prosecution", "Prosecution", "rebuts"),
    ("defense", "Defense", "responds"),
    ("mediator", "Mediator", "assesses"),
)


def debate_flow() -> str:
    """The order of the debate, so the analyst knows who answers whom."""
    steps = '<span class="rv-sep">›</span>'.join(
        f'<span class="rv-step role-{role}"><i></i>{name} <em>{verb}</em></span>'
        for role, name, verb in _FLOW
    )
    return f'<div class="rv-flow">{steps}</div>'


def _evidence(labels: Sequence[str]) -> str:
    if not labels:
        return ""
    items = "".join(f"<li>{escape(label)}</li>" for label in labels)
    return f'<ul class="rv-evidence" aria-label="Evidence">{items}</ul>'


def mediator_header(outcomes: Sequence[str]) -> str:
    """The mediator's heading, with a count of its verdicts."""
    counts = {outcome: outcomes.count(outcome) for outcome in OUTCOME_LABELS if outcome in outcomes}
    tally = "".join(
        badge(f"{count} {OUTCOME_LABELS[outcome].lower()}", (VERDICT_COLORS[outcome], PANEL))
        for outcome, count in counts.items()
    )
    return (
        '<div class="rv-mediator-head">'
        '<div><div class="rv-kicker">Mediator · final assessment</div>'
        '<div class="rv-lead">Weighs both sides on each prosecution finding. '
        "This is where the debate lands.</div></div>"
        f'<div class="rv-tally">{tally}</div></div>'
    )


def verdict(
    number: int,
    claim: str,
    outcome: str | None,
    assessment: str,
    questions: Sequence[str],
    evidence: Sequence[str],
) -> str:
    """One prosecution finding and the mediator's verdict on it."""
    status = outcome_badge(outcome) if outcome else badge("Not assessed", (SECONDARY_TEXT, PANEL))
    body = f'<p class="rv-assessment">{escape(assessment)}</p>' if assessment else ""
    if questions:
        body += '<div class="rv-questions"><span>Open questions</span><ul>' + "".join(
            f"<li>{escape(question)}</li>" for question in questions
        ) + "</ul></div>"
    return (
        '<div class="rv-verdict">'
        f'<div class="rv-verdict-head"><span class="rv-num role-prosecution">P{number}</span>'
        f'<div class="rv-claim">{escape(claim)}</div>{status}</div>'
        f"{body}{_evidence(evidence)}</div>"
    )


def debate_turn(speaker: str, position: str, claim: str, evidence: Sequence[str]) -> str:
    """One later turn of the debate on a finding, coloured by who speaks."""
    role = SPEAKER_ROLES.get(speaker, "mediator")
    return (
        f'<div class="rv-turn role-{role}">'
        f'<div class="rv-turn-meta"><span class="rv-who">{escape(speaker)}</span>'
        f'<span class="rv-position">{escape(POSITION_LABELS.get(position, position))}</span></div>'
        f'<div class="rv-turn-text">{escape(claim)}</div>{_evidence(evidence)}</div>'
    )


def opening_argument(
    role: str, title: str, subtitle: str, prefix: str, findings: Sequence[tuple[str, Sequence[str]]]
) -> str:
    """One side's opening findings: the starting point of the debate."""
    items = "".join(
        f'<li><span class="rv-num role-{role}">{prefix}{number}</span>'
        f"<div>{escape(claim)}{_evidence(evidence)}</div></li>"
        for number, (claim, evidence) in enumerate(findings, start=1)
    )
    return (
        f'<div class="rv-side role-{role}"><div class="rv-kicker">{escape(title)}</div>'
        f'<div class="rv-lead">{escape(subtitle)}</div><ol>{items}</ol></div>'
    )


def _review_css() -> str:
    prosecution, prosecution_tint = ROLE_COLORS["prosecution"]
    defense, defense_tint = ROLE_COLORS["defense"]
    mediator, _ = ROLE_COLORS["mediator"]
    return f"""
/* Debate review. Hierarchy: the mediator's conclusion (framed, first), then the thread of
   turns under each verdict, then the two opening arguments (light, last). */
.role-prosecution {{ --role: {prosecution}; --tint: {prosecution_tint}; }}
.role-defense {{ --role: {defense}; --tint: {defense_tint}; }}
.role-mediator {{ --role: {mediator}; --tint: {LAVENDER_TINT}; }}

.rv-flow {{
    display: flex; flex-wrap: wrap; align-items: center; gap: 0.3rem;
    font-size: 0.76rem; color: {SECONDARY_TEXT}; margin: 0.6rem 0 1rem;
}}
.rv-step {{
    display: inline-flex; align-items: center; gap: 0.35rem;
    padding: 0.15rem 0.6rem; border-radius: 999px; background: var(--tint); color: {CHARCOAL};
}}
.rv-step i {{ width: 6px; height: 6px; border-radius: 50%; background: var(--role); }}
.rv-step em {{ font-style: normal; color: {SECONDARY_TEXT}; }}
.rv-step.role-mediator {{ background: {VIOLET}; color: {PANEL}; font-weight: 600; }}
.rv-step.role-mediator i {{ background: {PANEL}; }}
.rv-step.role-mediator em {{ color: {LAVENDER_TINT}; }}
.rv-sep {{ color: {LAVENDER}; }}

.rv-kicker {{
    font-size: 0.7rem; font-weight: 600; letter-spacing: 0.09em; text-transform: uppercase;
    color: var(--role, {VIOLET});
}}
.rv-lead {{ font-size: 0.84rem; color: {SECONDARY_TEXT}; margin-top: 0.1rem; }}
.rv-num {{
    flex: none; display: inline-grid; place-items: center; min-width: 1.9rem; height: 1.35rem;
    padding: 0 0.35rem; border-radius: 6px; background: var(--tint); color: var(--role);
    font: 600 0.72rem "JetBrains Mono", monospace;
}}
.rv-evidence {{
    list-style: none;
    padding: 0;
    margin: 0.35rem 0 0;
    display: flex;
    flex-wrap: wrap;
    gap: 0.3rem;
}}
.rv-evidence li {{
    font-size: 0.72rem; color: {SECONDARY_TEXT}; background: {BACKGROUND};
    border: 1px solid {BORDER}; border-radius: 5px; padding: 0.05rem 0.45rem; margin: 0;
}}

/* Level 1: the mediator. */
.st-key-mediator_block {{
    background: {PANEL};
    border: 1px solid {LAVENDER};
    border-radius: 14px;
    padding: 1.2rem 1.4rem 0.6rem;
    box-shadow: 0 1px 2px rgba(43, 46, 53, 0.04), 0 10px 28px rgba(107, 63, 222, 0.09);
    gap: 0.4rem;
}}
.rv-mediator-head {{
    display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem;
    padding-bottom: 0.8rem; border-bottom: 1px solid {BORDER};
}}
.rv-mediator-head .rv-kicker {{ color: {VIOLET}; font-size: 0.74rem; }}
.rv-tally {{ display: flex; flex-wrap: wrap; justify-content: flex-end; gap: 0.3rem; }}
.rv-tally .case-badge {{ border: 1px solid currentColor; margin: 0; }}
.rv-verdict {{ padding: 0.7rem 0 0.1rem; }}
.rv-verdict-head {{ display: flex; align-items: flex-start; gap: 0.7rem; }}
.rv-verdict-head .case-badge {{ margin: 0 0 0 auto; border: 1px solid currentColor; }}
.rv-claim {{ font-weight: 600; font-size: 0.95rem; line-height: 1.4; }}
.rv-assessment {{ margin: 0.45rem 0 0 2.6rem; font-size: 0.9rem; line-height: 1.55; }}
.rv-questions {{ margin: 0.4rem 0 0 2.6rem; font-size: 0.84rem; }}
.rv-questions span {{
    color: {SECONDARY_TEXT};
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}}
.rv-questions ul {{ margin: 0.15rem 0 0; padding-left: 1.1rem; }}
.rv-verdict .rv-evidence {{ margin-left: 2.6rem; }}
.st-key-mediator_block [data-testid="stExpander"] {{ margin-left: 2.6rem; }}
.st-key-mediator_block [data-testid="stExpander"] details {{
    border: none; border-left: 2px solid {BORDER}; border-radius: 0; background: none;
}}
.st-key-mediator_block [data-testid="stExpander"] summary {{
    font-size: 0.8rem; color: {SECONDARY_TEXT}; padding: 0.3rem 0.7rem;
}}
.st-key-mediator_block [data-testid="stExpander"] summary:hover {{ color: {VIOLET}; }}
.st-key-mediator_block hr {{ margin: 0.2rem 0; border-color: {BORDER}; }}

/* Level 2: the turns of the debate on one finding, as a thread. */
.rv-turn {{
    position: relative;
    padding: 0.15rem 0 0.55rem 0.9rem;
    border-left: 2px solid var(--role);
    margin-left: -0.75rem;
}}
.rv-turn-meta {{ display: flex; align-items: center; gap: 0.5rem; }}
.rv-who {{
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--role);
}}
.rv-position {{
    font-size: 0.72rem;
    color: {SECONDARY_TEXT};
    background: var(--tint);
    border-radius: 999px;
    padding: 0 0.5rem;
}}
.rv-turn-text {{ font-size: 0.86rem; line-height: 1.5; margin-top: 0.1rem; }}

/* Level 3: the opening arguments, light. */
.rv-section {{
    font-size: 0.7rem; font-weight: 600; letter-spacing: 0.09em; text-transform: uppercase;
    color: {SECONDARY_TEXT}; margin: 1.4rem 0 0.2rem;
}}
.rv-side {{ border-top: 2px solid var(--role); padding-top: 0.7rem; }}
.rv-side ol {{ list-style: none; padding: 0; margin: 0.7rem 0 0; display: grid; gap: 0.75rem; }}
.rv-side > ol > li {{ display: flex; gap: 0.6rem; margin: 0; font-size: 0.88rem; line-height: 1.5; }}
"""


def css() -> str:
    return f"""
<style>
.case-badge {{
    display: inline-block;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 500;
    white-space: nowrap;
    margin-right: 0.4rem;
}}
.case-head {{ display: flex; align-items: center; gap: 0.4rem; margin: -0.6rem 0 0.2rem; }}
.case-sub {{ color: {SECONDARY_TEXT}; font-size: 0.9rem; }}
.case-sub code {{ font-family: "JetBrains Mono", monospace; font-size: 0.82rem; background: none; }}
.case-stats {{ display: flex; flex-wrap: wrap; gap: 0.5rem; margin: 0.4rem 0 0.6rem; }}
.case-stat {{
    background: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 0.3rem 0.75rem;
    line-height: 1.3;
}}
.case-stat span {{
    display: block;
    color: {SECONDARY_TEXT};
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}}
.case-stat b {{ font-size: 0.95rem; font-weight: 600; }}
/* The analyst's decision is the one thing on the page only a person can do: make it stand out. */
.st-key-decision_panel {{
    background: {LAVENDER_TINT};
    border: 1.5px solid {VIOLET} !important;
    border-radius: 12px;
    padding: 1rem;
}}
{_review_css()}
</style>
"""
