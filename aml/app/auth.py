"""Which analyst is using this browser tab.

The analyst picks their name from config.ANALYSTS on the sign-in page. The name is kept in
this tab's session only: closing or reloading the tab asks again. It labels each decision for
the audit trail and the dashboard. It is not authentication: anyone can pick any name.
"""

from __future__ import annotations

import streamlit as st

from agents import config

SESSION_KEY = "analyst"
# Chat state that belongs to one analyst: cleared on switching, so the next analyst starts a
# new conversation and their messages are traced under a new session.
CHAT_KEYS = ("messages", "conversation_id", "selected_alert_id")


def current_analyst() -> str | None:
    """The signed-in analyst's name, or None. A name since removed from the list counts as none."""
    name = st.session_state.get(SESSION_KEY)
    return name if name in config.ANALYSTS else None


def sign_in(name: str) -> None:
    """Remember the analyst for this tab. ValueError if the name is not in config.ANALYSTS."""
    if name not in config.ANALYSTS:
        raise ValueError(f"analyst must be one of: {', '.join(config.ANALYSTS)}.")
    st.session_state[SESSION_KEY] = name


def sign_out() -> None:
    """Forget the analyst and their conversation with the assistant."""
    for key in (SESSION_KEY, *CHAT_KEYS):
        st.session_state.pop(key, None)
