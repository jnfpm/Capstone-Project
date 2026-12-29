"""Authenticate against MongoDB once per Streamlit session."""

import streamlit as st
from credentials import verify
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure, PyMongoError

from agents import config
from agents.store import DATABASE


class AuthenticationUnavailable(Exception):
    """The account could not be checked. Never expose database details to the browser."""


def _load_user(username: str) -> dict | None:
    if not config.MONGODB_URI:
        raise AuthenticationUnavailable

    fields = {"_id": 0, "name": 1, "analyst_label": 1, "password_hash": 1, "is_active": 1}
    # Retry a connection failure once. Disable driver retries to avoid extra attempts.
    for attempt in range(2):
        try:
            with MongoClient(
                config.MONGODB_URI,
                serverSelectionTimeoutMS=5000,
                connectTimeoutMS=5000,
                socketTimeoutMS=5000,
                retryReads=False,
            ) as client:
                return client[DATABASE]["users"].find_one({"username": username}, fields)
        except ConnectionFailure:
            if attempt:
                break
        except (PyMongoError, ValueError, OSError):
            break
    raise AuthenticationUnavailable


def current_analyst() -> str | None:
    """A display name can change, but the label on decisions stays the same."""
    return st.session_state.get("signed_in_account", {}).get("analyst_label")


def sign_in(username: str, password: str) -> bool:
    username = username.strip().lower()
    if not username or not password:
        return False

    user = _load_user(username) or {}
    if not verify(user.get("password_hash"), password) or user.get("is_active") is not True:
        return False
    if any(
        not isinstance(user.get(key), str) or not user[key].strip()
        for key in ("name", "analyst_label")
    ):
        return False

    # Keep only the public identity, never the password hash or the database document.
    st.session_state["signed_in_account"] = {
        "username": username,
        "name": user["name"],
        "analyst_label": user["analyst_label"],
    }
    return True


def account_menu() -> None:
    name = st.session_state["signed_in_account"]["name"]
    initials = "".join(word[0] for word in name.split())
    with st.popover(initials, key="account_menu", type="tertiary"):
        st.text(name)
        st.caption("AML Analyst")
        # Clear the chat, selected case, consent and navigation together before the rerun.
        st.button("Sign out", icon=":material/logout:", on_click=st.session_state.clear)
