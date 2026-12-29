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
    grid-template-columns: 5px 1.3fr 2.4fr 1.3fr 0.8fr 0.9fr 1.7rem;
    align-items: center;
    column-gap: 1.25rem;
    padding: 0.95rem 1.25rem 0.95rem 0;
    background: linear-gradient(90deg, {PANEL} 70%, {LAVENDER_TINT} 100%);
    border: 1px solid {BORDER};
    border-radius: 12px;
    color: {CHARCOAL};
    /* Resting depth: a soft violet-tinted shadow lifts every card off the cream page. */
    box-shadow: 0 1px 2px rgba(43, 46, 53, 0.06), 0 3px 10px rgba(107, 63, 222, 0.07);
    transition: border-color 140ms, box-shadow 140ms, transform 140ms;
}}
[class*="st-key-alert_card_"]:hover .alert-card {{
    border-color: {LAVENDER};
    box-shadow: 0 2px 4px rgba(43, 46, 53, 0.06), 0 10px 24px rgba(107, 63, 222, 0.16);
    transform: translateY(-2px);
}}
[class*="st-key-alert_card_"]:focus-within .alert-card {{
    outline: 2px solid {VIOLET};
    outline-offset: 2px;
}}

/* Coloured bar on the left edge: the risk level at a glance. */
.alert-card .ac-accent {{ align-self: stretch; margin: -0.95rem 0; border-radius: 12px 0 0 12px; }}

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
.alert-card .ac-bar {{ flex: 1; max-width: 90px; height: 6px; border-radius: 3px; background: {LAVENDER_TINT}; overflow: hidden; }}
.alert-card .ac-bar span {{
    display: block;
    height: 100%;
    border-radius: 3px;
    background: linear-gradient(90deg, {LAVENDER}, {VIOLET});
}}

.alert-card .ac-badge {{
    display: inline-block;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 500;
    white-space: nowrap;
}}
.alert-card .ac-chevron {{
    display: grid;
    place-items: center;
    width: 1.7rem;
    height: 1.7rem;
    border-radius: 50%;
    background: {LAVENDER_TINT};
    color: {VIOLET};
    font-size: 1.2rem;
    line-height: 1;
    transition: background 140ms, color 140ms;
}}
[class*="st-key-alert_card_"]:hover .ac-chevron {{ background: {VIOLET}; color: {PANEL}; }}

/* An invisible button covers the whole card, so the card itself is clickable.
   Streamlit sizes a button's container to its label, which inset alone does not undo:
   without width: 100% only the first ~120px of the card (the "Alert #" part) could be clicked. */
[class*="st-key-open_alert_"] {{
    position: absolute;
    inset: 0;
    width: 100%;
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


SUMMARY_TILE_CSS = f"""
<style>
.summary-tiles {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 1.1rem;
    margin: 0.9rem 0 1.3rem;
}}
/* A clean card held by a small violet pin: it reads as pinned to the board. */
.summary-tile {{
    position: relative;
    background: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 1.05rem 1.2rem 0.9rem;
    box-shadow: 0 1px 2px rgba(43, 46, 53, 0.05), 0 8px 20px rgba(107, 63, 222, 0.09);
}}
.summary-tile::before {{
    content: "";
    position: absolute;
    top: -6px;
    left: 50%;
    width: 12px;
    height: 12px;
    transform: translateX(-50%);
    border-radius: 50%;
    background: radial-gradient(circle at 35% 30%, {LAVENDER} 0%, {VIOLET} 65%);
    box-shadow: 0 2px 4px rgba(43, 46, 53, 0.3);
}}
.summary-tile .sum-label {{
    display: flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.72rem;
    font-weight: 500;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: {SECONDARY_TEXT};
}}
.summary-tile .sum-label i {{ width: 8px; height: 8px; border-radius: 50%; }}
.summary-tile .sum-value {{
    font-size: 2rem;
    font-weight: 650;
    line-height: 1.15;
    margin-top: 0.25rem;
    color: {CHARCOAL};
    font-variant-numeric: tabular-nums;
}}
.summary-tile .sum-note {{ font-size: 0.78rem; color: {SECONDARY_TEXT}; }}
</style>
"""


def summary_tiles(tiles: list[tuple[str, int | str, str, str]]) -> None:
    """The headline numbers as pinned cards: (label, value, short note, meaning colour).

    A whole number is shown with thousands separators; text (a share, an amount) as given.
    """
    cards = "".join(
        f'<div class="summary-tile"><div class="sum-label"><i style="background:{color}"></i>'
        f'{escape(label)}</div><div class="sum-value">'
        f'{f"{value:,}" if isinstance(value, int) else escape(value)}</div>'
        f'<div class="sum-note">{escape(note)}</div></div>'
        for label, value, note, color in tiles
    )
    st.html(SUMMARY_TILE_CSS + f'<div class="summary-tiles">{cards}</div>')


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
          <span class="ac-bar"><span style="width:{score * 100:.0f}%"></span></span>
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
