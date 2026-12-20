"""Entry point for the CLEAR app: page setup and side menu."""

from __future__ import annotations

import streamlit as st

from agents import tracing
from styles import ICON_PATH, apply_branding

tracing.enable()  # Sends traces only when Langfuse keys are configured.

st.set_page_config(page_title="CLEAR AML", page_icon=str(ICON_PATH), layout="wide")
apply_branding()

# The case page (pages/case.py) is opened from the Alerts page, so it is not in the menu.
navigation = st.navigation(
    [
        st.Page("pages/alerts.py", title="Alerts", icon=":material/notifications:", default=True),
        st.Page("pages/dashboard.py", title="Dashboard", icon=":material/monitoring:"),
        st.Page("pages/assistant.py", title="Assistant", icon=":material/forum:"),
        st.Page("pages/case.py", title="Case", url_path="case", visibility="hidden"),
    ],
    position="top",  # Menu across the top. Use "sidebar" for the side menu.
)
navigation.run()
