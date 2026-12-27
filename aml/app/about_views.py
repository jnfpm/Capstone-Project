"""Interactive CLEAR guide and local email drafts."""

import base64
import os
from urllib.parse import quote
from uuid import uuid4

import streamlit as st
from styles import ASSETS


def render_page(template: str) -> None:
    """Both pages use the same support address for local email drafts."""
    email = os.getenv("CLEAR_FEEDBACK_EMAIL", "").strip() or "clearsupportcenter@gmail.com"
    st.html(ASSETS / "about.css")
    st.html(
        template.replace("{{recipient}}", quote(email, safe="@.+-_")), unsafe_allow_javascript=True
    )


def how_clear_works() -> None:
    """Load example screenshots only when the guide is opened."""
    guide = (ASSETS / "guide.html").read_text(encoding="utf-8")
    for shot in ("alerts", "case", "results", "decision", "assistant", "activity", "transactions"):
        image = (ASSETS / "guide" / f"{shot}.png").read_bytes()
        guide = guide.replace("{{" + shot + "}}", base64.b64encode(image).decode("ascii"))
    render_page(guide)


def feedback() -> None:
    """Keep the text in the browser and start a fresh draft after an analyst switch."""
    if "feedback_id" not in st.session_state:
        st.session_state.feedback_id = uuid4().hex
    template = (ASSETS / "feedback.html").read_text(encoding="utf-8")
    render_page(template.replace("{{draft_id}}", st.session_state.feedback_id))
