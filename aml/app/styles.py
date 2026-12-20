"""Shared look of the app: the CLEAR logo in the top-right corner of every page.

Colours and fonts live in .streamlit/config.toml; this file only adds what the
theme cannot do on its own.
"""

from __future__ import annotations

import base64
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
    right: 3.75rem;  /* Leave room for Streamlit's menu button. */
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
</style>
"""


def apply_branding() -> None:
    """Show the CLEAR logo and name in the top-right corner of the page."""
    st.html(
        _BRAND_CSS
        + '<div class="clear-brand">'
        + f'<img src="data:image/png;base64,{_header_icon_base64()}" alt="CLEAR logo">'
        + "<span>CLEAR</span>"
        + "</div>"
    )
