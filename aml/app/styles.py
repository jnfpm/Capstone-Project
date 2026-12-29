"""Shared look of the app: the CLEAR logo in the top-right corner of every page.

Colours and fonts live in .streamlit/config.toml; this file only adds what the
theme cannot do on its own.
"""

from __future__ import annotations

import base64
from html import escape
from pathlib import Path

import streamlit as st

ASSETS = Path(__file__).parent / "assets"
ICON_PATH = ASSETS / "clear_icon.png"  # Original colours: browser tab icon.
HEADER_ICON_PATH = ASSETS / "clear_icon_header.png"  # Cream and deep violet, for the lilac header.

# Brand: violet only for what matters (main buttons, links, the selected alert).
VIOLET = "#6B3FDE"
LAVENDER = "#B08AE9"  # Sidebar lilac.
LAVENDER_TINT = "#F1EAFC"  # Quiet highlight: selected row, highlighted evidence, AI notice.
CHARCOAL = "#2B2E35"  # Text.

# Neutrals.
BACKGROUND = "#FCF9F2"  # Warm cream pages.
PANEL = "#FFFFFF"  # Panels and inputs.
BORDER = "#E8E1EC"
SECONDARY_TEXT = "#6B6678"  # Warm grey with a hint of lilac.

# Mediator verdicts: muted and deliberately not purple, so they read as meaning, not decoration.
VERDICT_COLORS = {
    "supported": "#2E8B6A",
    "partially_supported": "#C98A1A",
    "not_supported": "#C2453D",
    "inconclusive": "#7A7F8C",
}

# Debate roles: (accent, background). The two sides get opposite warm/cool tints; the mediator
# wears the brand (white with a violet frame) because its assessment is the one that counts.
ROLE_COLORS = {
    "prosecution": ("#B5523B", "#FBEEEA"),  # terracotta
    "defense": ("#2F6E9E", "#EAF2F8"),  # steel blue
    "mediator": (VIOLET, PANEL),
}


def _header_icon_base64() -> str:
    # Read on every run (it is tiny), so a changed icon shows up without restarting.
    return base64.b64encode(HEADER_ICON_PATH.read_bytes()).decode()


_BRAND_CSS = f"""
<style>
/* Lilac header bar, the same colour as the sidebar. */
header[data-testid="stHeader"] {{
    background: {LAVENDER};
}}
.clear-brand {{
    position: fixed;
    top: 0.85rem;
    right: 9rem;  /* Leave room for the analyst menu. */
    z-index: 999991;  /* Sit above Streamlit's header bar. */
    display: flex;
    align-items: center;
    gap: 0.6rem;
    pointer-events: none;
}}
.clear-brand img {{
    width: 30px;
    height: 30px;
}}
.clear-brand span {{
    font-family: "Inter", sans-serif;
    font-weight: 500;
    font-size: 1.05rem;
    letter-spacing: 0.35em;  /* Wide spacing, like the logo's wordmark. */
    color: {CHARCOAL};
}}
.st-key-account_menu {{
    position: fixed;
    top: .55rem;
    right: 3.4rem;
    z-index: 999992;
    width: fit-content !important;
}}
.st-key-account_menu button {{
    color: #432189;
    background: #f1eafc;
    border-radius: 2rem;
    padding: .3rem .6rem;
    font-weight: 600;
}}
@media (max-width: 900px) {{
    .clear-brand {{ display: none; }}
}}
/* AI notice: a slim inline note wherever AI output or AI data use is explained. */
.ai-notice {{
    display: flex;
    gap: 0.55rem;
    align-items: flex-start;
    background: {LAVENDER_TINT};
    border-left: 3px solid {VIOLET};
    border-radius: 0 6px 6px 0;
    padding: 0.5rem 0.8rem;
    color: {CHARCOAL};
    font-size: 0.84rem;
    line-height: 1.5;
}}
.ai-notice svg {{ flex: none; width: 16px; height: 16px; margin-top: 0.15rem; }}
.ai-notice b {{ color: {VIOLET}; font-weight: 600; margin-right: 0.3rem; }}
</style>
"""

# A warning triangle in the brand violet, for ai_notice().
_NOTICE_ICON = (
    f'<svg viewBox="0 0 24 24" fill="none" stroke="{VIOLET}" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/>'
    '<line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
)


def ai_notice(title: str, text: str) -> None:
    """Show a branded notice about AI output or AI data use. title and text are plain text."""
    st.html(
        f'<div class="ai-notice" role="note">{_NOTICE_ICON}'
        f"<div><b>{escape(title)}.</b>{escape(text)}</div></div>"
    )


def apply_branding() -> None:
    """Show the CLEAR logo and name in the top-right corner of the page."""
    st.html(
        _BRAND_CSS
        + '<div class="clear-brand">'
        + f'<img src="data:image/png;base64,{_header_icon_base64()}" alt="CLEAR logo">'
        + "<span>CLEAR</span>"
        + "</div>"
    )
