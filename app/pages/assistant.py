"""Assistant page: general chat with the CLEAR AML assistant."""

from __future__ import annotations

from uuid import uuid4

import streamlit as st

from clear import tracing
from clear.agents.chat_agent import ChatAgentError, run_chat_turn
from styles import ASSETS, ai_notice

# Chat icons in the CLEAR palette: a robot with our logo, and a plain analyst figure.
AVATARS = {
    "assistant": str(ASSETS / "assistant_avatar.png"),
    "user": str(ASSETS / "user_avatar.png"),
}

st.title("CLEAR AML Assistant")
st.caption("An AI decision-support tool for reviewing AML alerts.")

ai_notice(
    "How your data is used",
    "Your messages and any alert evidence used by the assistant are sent to the "
    "configured AI provider. A full alert review may make up to 18 additional model calls. "
    "Conversations are recorded in our monitoring tool (Langfuse, EU) for 30 days to "
    "find and fix errors. Do not enter unnecessary personal or confidential information.",
)
# Streamlit forgets widget values when the analyst leaves the page, which made the chat restart
# after a trip to Alerts. Restore the copies saved at the end of the last visit (as on Alerts).
for key, default in (("assistant_consent", False), ("assistant_alert_id", 0)):
    if key not in st.session_state:
        st.session_state[key] = st.session_state.get(f"saved_{key}", default)
# The case page's "Ask the assistant" button opens this page with its alert selected.
if "assistant_alert_request" in st.session_state:
    st.session_state.assistant_alert_id = st.session_state.pop("assistant_alert_request")

consent = st.checkbox(
    "I understand my messages and selected alert evidence may be sent to the configured AI "
    "provider and recorded for monitoring.",
    key="assistant_consent",
)
selected_alert_value = st.number_input(
    "Selected alert row_id (optional)",
    min_value=0,
    step=1,
    key="assistant_alert_id",
    help="Enter an alert row_id, or ask the assistant to list available alerts.",
)
selected_alert_id: int | None = int(selected_alert_value) if selected_alert_value else None
st.session_state.saved_assistant_consent = consent
st.session_state.saved_assistant_alert_id = selected_alert_value

if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.conversation_id = uuid4().hex
if st.session_state.get("selected_alert_id") != selected_alert_id:
    # A new alert starts a new conversation, so its traces get a new session.
    st.session_state.messages = []
    st.session_state.conversation_id = uuid4().hex
    st.session_state.selected_alert_id = selected_alert_id

for message in st.session_state.messages:
    with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
        st.markdown(message["content"])

if not consent:
    st.info("Agree to the data notice before starting a conversation.")

prompt = st.chat_input("Ask about an alert or request a review.", disabled=not consent)
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]), st.spinner("Thinking..."):
        try:
            result = run_chat_turn(
                st.session_state.messages,
                st.session_state.tools,  # made once per tab in main.py
                selected_alert_id=selected_alert_id,
                session_id=st.session_state.conversation_id,
            )
        except (ChatAgentError, ValueError) as error:
            st.error(str(error))
        else:
            st.markdown(result.text)
            if result.tools_used:
                st.caption(f"Tools used: {', '.join(result.tools_used)}")
            # The tool log goes back to the model in later turns, so it knows what it did.
            st.session_state.messages.append(
                {"role": "assistant", "content": result.text, "tool_log": list(result.tool_log)}
            )
        finally:
            tracing.flush()  # Send this request's trace now, even if it failed.
