"""Sign-in page: the analyst picks their name before using the app."""

from __future__ import annotations

import auth
import streamlit as st
from styles import ai_notice

from agents import config

_, middle, _ = st.columns([1, 1.4, 1])
with middle:
    st.title("Who's reviewing?")
    st.caption("CLEAR helps compliance analysts review anti-money-laundering alerts.")
    ai_notice(
        "You are using an AI system",
        "CLEAR uses AI models to score transactions and to argue for and against each alert. "
        "Its output supports your review; it can be wrong, and the decisions are yours.",
    )
    with st.form("sign_in", border=False):
        name = st.selectbox("Your name", config.ANALYSTS, index=None, placeholder="Choose…")
        submitted = st.form_submit_button("Continue", type="primary", width="stretch")
    st.caption(
        "Your name is saved with each decision you make, as an audit trail of who decided "
        "what, and is shown on the Dashboard. It is kept for this browser tab only until you "
        "switch analyst or close the tab."
    )
    if submitted:
        if name is None:
            st.warning("Choose your name to continue.")
        else:
            auth.sign_in(name)
            st.rerun()
