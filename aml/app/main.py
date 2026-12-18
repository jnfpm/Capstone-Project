"""Streamlit chat interface for CLEAR alert review."""

from __future__ import annotations

import sys
from pathlib import Path
from uuid import uuid4

import streamlit as st

# Streamlit puts only this file's folder on the import path. The repository root makes the
# agents package importable where the project is not installed, as on Community Cloud.
ROOT = str(Path(__file__).resolve().parents[2])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from agents import tracing
from agents.chat_agent import ChatAgentError, run_chat_turn
from agents.chat_tools import make_chat_tools
from agents.store import make_store

tracing.enable()  # Sends traces only when Langfuse keys are configured.

st.set_page_config(page_title="CLEAR AML Assistant", page_icon="🔎")
st.title("CLEAR AML Assistant")
st.caption("An AI decision-support tool for reviewing AML alerts.")

st.warning(
    "Your messages and any alert evidence used by the assistant are sent to the "
    "configured AI provider. A full alert review may make up to 18 additional model calls. "
    "Conversations are recorded in our monitoring tool (Langfuse, EU) for 30 days to "
    "find and fix errors. Do not enter unnecessary personal or confidential information."
)
consent = st.checkbox(
    "I understand my messages and selected alert evidence may be sent to the configured AI "
    "provider and recorded for monitoring."
)
selected_alert_value = st.number_input(
    "Selected alert row_id (optional)",
    min_value=0,
    value=0,
    step=1,
    help="Enter an alert row_id, or ask the assistant to list available alerts.",
)
selected_alert_id: int | None = int(selected_alert_value) if selected_alert_value else None

# Once per browser tab: every message runs this file again, and a MongoDB client holds a pool
# of connections. make_store() picks MongoDB Atlas when MONGODB_URI is set, local files otherwise.
if "store" not in st.session_state:
    st.session_state.store = make_store()
    st.session_state.tools = make_chat_tools(st.session_state.store)

if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.conversation_id = uuid4().hex
if st.session_state.get("selected_alert_id") != selected_alert_id:
    # A new alert starts a new conversation, so its traces get a new session.
    st.session_state.messages = []
    st.session_state.conversation_id = uuid4().hex
    st.session_state.selected_alert_id = selected_alert_id

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if not consent:
    st.info("Agree to the data notice before starting a conversation.")

prompt = st.chat_input("Ask about an alert or request a review.", disabled=not consent)
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"), st.spinner("Thinking..."):
        try:
            result = run_chat_turn(
                st.session_state.messages,
                st.session_state.tools,
                selected_alert_id=selected_alert_id,
                session_id=st.session_state.conversation_id,
            )
        except (ChatAgentError, ValueError) as error:
            st.error(str(error))
        else:
            st.markdown(result.text)
            if result.tools_used:
                st.caption(f"Tools used: {', '.join(result.tools_used)}")
            st.session_state.messages.append(
                {"role": "assistant", "content": result.text}
            )
        finally:
            tracing.flush()  # Send this request's trace now, even if it failed.
