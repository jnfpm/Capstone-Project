"""Entry point for the CLEAR app: page setup and side menu."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Streamlit puts only this file's folder on the import path. The repository root makes the
# agents package importable where the project is not installed, as on Community Cloud.
ROOT = str(Path(__file__).resolve().parents[2])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from styles import ICON_PATH, apply_branding

from agents import tracing
from agents.chat_tools import make_chat_tools
from agents.store import make_store

tracing.enable()  # Sends traces only when Langfuse keys are configured.

st.set_page_config(page_title="CLEAR AML", page_icon=str(ICON_PATH), layout="wide")
apply_branding()

# Once per browser tab, before any page runs, so every page shares it: a MongoDB client holds a
# pool of connections. make_store() picks MongoDB Atlas when MONGODB_URI is set, local files
# otherwise.
if "store" not in st.session_state:
    st.session_state.store = make_store()
    st.session_state.tools = make_chat_tools(st.session_state.store)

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
