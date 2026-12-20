"""Reusable pieces of the app's interface."""

from __future__ import annotations

from html import escape

import pandas as pd
import streamlit as st

from styles import BORDER, CHARCOAL, LAVENDER, LAVENDER_TINT, PANEL, SECONDARY_TEXT, VIOLET

# Muted colours, kept apart from the brand violet so they read as meaning.
RISK_STYLES = {
    "High": ("#C2453D", "#FBECEB"),
    "Medium": ("#C98A1A", "#FBF3E4"),
    "Low": ("#7A7F8C", "#F1F1F4"),
}
STATUS_STYLES = {
    "Pending": ("#6B6678", "#F1F1F4"),
    "In review": (VIOLET, LAVENDER_TINT),
    "Escalated": ("#C2453D", "#FBECEB"),
    "Closed": ("#2E8B6A", "#E8F4EF"),
}

ALERT_CARD_CSS = f"""
<style>
/* Less space between cards than between other page elements. */
.st-key-alert_list {{ gap: 0.6rem; }}

[class*="st-key-alert_card_"] {{ position: relative; }}

.alert-card {{
    display: grid;
    grid-template-columns: 4px 1.3fr 2.4fr 1.3fr 0.8fr 0.9fr 1rem;
    align-items: center;
    column-gap: 1.25rem;
    padding: 0.9rem 1.25rem 0.9rem 0;
    background: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 8px;
    color: {CHARCOAL};
    transition: border-color 120ms, box-shadow 120ms, transform 120ms;
}}
[class*="st-key-alert_card_"]:hover .alert-card {{
    border-color: {LAVENDER};
    box-shadow: 0 4px 14px rgba(43, 46, 53, 0.08);
    transform: translateY(-1px);
}}
[class*="st-key-alert_card_"]:focus-within .alert-card {{
    outline: 2px solid {VIOLET};
    outline-offset: 2px;
}}

/* Coloured bar on the left edge: the risk level at a glance. */
.alert-card .ac-accent {{ align-self: stretch; margin: -0.9rem 0; border-radius: 8px 0 0 8px; }}

.alert-card .ac-label {{
    display: block;
    font-size: 0.72rem;
    font-weight: 500;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: {SECONDARY_TEXT};
    margin-bottom: 0.15rem;
}}
.alert-card .ac-id {{ font-weight: 600; font-size: 1rem; }}
.alert-card .ac-time {{ font-size: 0.85rem; color: {SECONDARY_TEXT}; }}
.alert-card .ac-accounts {{ font-size: 0.85rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.alert-card code {{
    font-family: "JetBrains Mono", monospace;
    font-size: 0.8rem;
    background: none;
    padding: 0;
    color: {CHARCOAL};
}}
.alert-card .ac-arrow {{ color: {SECONDARY_TEXT}; margin: 0 0.35rem; }}

.alert-card .ac-score-row {{ display: flex; align-items: center; gap: 0.6rem; }}
.alert-card .ac-score-value {{ font-weight: 600; font-variant-numeric: tabular-nums; }}
.alert-card .ac-bar {{ flex: 1; max-width: 90px; height: 6px; border-radius: 3px; background: #EEECF2; overflow: hidden; }}
.alert-card .ac-bar span {{ display: block; height: 100%; border-radius: 3px; }}

.alert-card .ac-badge {{
    display: inline-block;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 500;
    white-space: nowrap;
}}
.alert-card .ac-chevron {{ color: {SECONDARY_TEXT}; font-size: 1.3rem; line-height: 1; }}
[class*="st-key-alert_card_"]:hover .ac-chevron {{ color: {VIOLET}; }}

/* An invisible button covers the whole card, so the card itself is clickable. */
[class*="st-key-open_alert_"] {{
    position: absolute;
    inset: 0;
    z-index: 1;
}}
[class*="st-key-open_alert_"] div,
[class*="st-key-open_alert_"] button {{
    width: 100%;
    height: 100%;
}}
[class*="st-key-open_alert_"] button {{
    opacity: 0;
    cursor: pointer;
}}
</style>
"""


def inject_alert_card_css() -> None:
    st.html(ALERT_CARD_CSS)


def _badge(text: str, colors: tuple[str, str]) -> str:
    color, background = colors
    return (
        f'<span class="ac-badge" style="color:{color};background:{background}">'
        f"{escape(text)}</span>"
    )


def alert_card(alert: pd.Series) -> bool:
    """Show one alert as a clickable horizontal card. Returns True when it is clicked."""
    row_id = int(alert["row_id"])
    risk_color = RISK_STYLES[alert["risk"]][0]
    when = pd.Timestamp(alert["timestamp"]).strftime("%d %b %Y · %H:%M")
    score = float(alert["score"])

    card = f"""
    <div class="alert-card">
      <div class="ac-accent" style="background:{risk_color}"></div>
      <div>
        <div class="ac-id">Alert #{row_id}</div>
        <div class="ac-time">{when}</div>
      </div>
      <div class="ac-accounts">
        <span class="ac-label">From → To</span>
        <code>{escape(str(alert["acct_from"]))}</code><span class="ac-arrow">→</span><code>{escape(str(alert["acct_to"]))}</code>
      </div>
      <div>
        <span class="ac-label">Risk score</span>
        <div class="ac-score-row">
          <span class="ac-score-value">{score:.2f}</span>
          <span class="ac-bar"><span style="width:{score * 100:.0f}%;background:{CHARCOAL}"></span></span>
        </div>
      </div>
      <div>{_badge(alert["risk"], RISK_STYLES[alert["risk"]])}</div>
      <div>{_badge(alert["status"], STATUS_STYLES[alert["status"]])}</div>
      <div class="ac-chevron">›</div>
    </div>
    """
    with st.container(key=f"alert_card_{row_id}"):
        st.html(card)
        return st.button(f"Open alert {row_id}", key=f"open_alert_{row_id}")
