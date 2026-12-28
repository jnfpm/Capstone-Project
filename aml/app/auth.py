"""Authentication is scoped to the current Streamlit browser session."""

import streamlit as st
from credentials import ACCOUNTS, verify

from agents import config


def current_analyst() -> str | None:
    """Decisions and dashboards use the original short analyst name."""
    name = ACCOUNTS.get(st.session_state.get("signed_in_user", ""), "").split(" ")[0]
    return name if name and name in config.ANALYSTS else None


def sign_in(username: str, password: str) -> bool:
    username = username.strip().lower()
    if not verify(username, password):
        return False
    if ACCOUNTS[username].split(" ")[0] not in config.ANALYSTS:
        return False
    st.session_state["signed_in_user"] = username
    return True


def account_menu() -> None:
    name = ACCOUNTS[st.session_state["signed_in_user"]]
    initials = "".join(word[0] for word in name.split())
    with st.popover(initials, key="account_menu", type="tertiary"):
        st.text(name)
        st.caption("AML Analyst")
        # Clear the chat, selected case, consent and navigation together before the rerun.
        st.button("Sign out", icon=":material/logout:", on_click=st.session_state.clear)
