"""Entry point for the CLEAR app: page setup and side menu."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Streamlit puts only this file's folder on the import path. The repository root makes the
# clear package importable where the project is not installed, as on Community Cloud.
ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import auth
from about_views import feedback, how_clear_works, knowledge_hub
from styles import ICON_PATH, apply_branding

from clear import tracing
from clear.tools.chat_tools import make_chat_tools
from clear.store import make_store

tracing.enable()  # Sends traces only when Langfuse keys are configured.

st.set_page_config(page_title="CLEAR AML", page_icon=str(ICON_PATH), layout="wide")

analyst = auth.current_analyst()
show_landing = analyst is None and not st.session_state.get("show_login", False)
if analyst is not None:
    apply_branding()
    # Open the store only after login. Each session gets its own tools.
    if "store" not in st.session_state:
        st.session_state.store = make_store()
        st.session_state.tools = make_chat_tools(st.session_state.store, auth.current_analyst)

if show_landing:
    pages = [st.Page("pages/landing.py", title="CLEAR AML", default=True)]
elif analyst is None:
    # Keep the existing login page as the only route until the analyst signs in.
    pages = [st.Page("pages/login.py", title="Sign in", icon=":material/person:", default=True)]
else:
    # The case page (pages/case.py) is opened from the Alerts page, so it is not in the menu.
    # In the top menu, the pages under "" come first; each named section is a dropdown.
    pages = {
        "": [
            st.Page(
                "pages/alerts.py", title="Alerts", icon=":material/notifications:", default=True
            ),
            st.Page("pages/assistant.py", title="Assistant", icon=":material/forum:"),
            st.Page("pages/case.py", title="Case", url_path="case", visibility="hidden"),
        ],
        "Dashboards": [
            st.Page("pages/activity.py", title="Analyst activity", icon=":material/group:"),
            st.Page("pages/transactions.py", title="Transactions", icon=":material/monitoring:"),
        ],
        "About": [
            st.Page(
                how_clear_works, title="How CLEAR Works", icon=":material/info:", url_path="about"
            ),
            st.Page(
                knowledge_hub,
                title="AML Knowledge Hub",
                icon=":material/school:",
                url_path="knowledge-hub",
            ),
            st.Page(feedback, title="Feedback", icon=":material/mail:"),
        ],
    }
navigation = st.navigation(pages, position="hidden" if analyst is None else "top")

if analyst is not None:
    auth.account_menu()

navigation.run()
