"""Interactive CLEAR guide, AML reference material and local email drafts."""

import base64
import os
import re
from html import escape
from urllib.parse import quote
from uuid import uuid4

import streamlit as st
from styles import ASSETS

from agents.regulation_retriever import DOCUMENTS


def knowledge_hub() -> None:
    """Render the educational examples without loading any case data."""
    template = (ASSETS / "knowledge.html").read_text(encoding="utf-8")
    urls = {doc["key"]: doc["url"] for doc in DOCUMENTS}
    # The EBA moved the consolidated PDF to a new address.
    urls["eba_gl_2021_02_2023_03"] = (
        "https://www.eba.europa.eu/sites/default/files/2023-11/"
        "EBA%20GL%202021%2002%20-%20consolidated%20%28amended%20by%20EBA%20GL%202023%2003%29_EN.pdf"
    )
    for key, url in urls.items():
        template = template.replace("{{" + key + "}}", escape(url))
    script = (ASSETS / "knowledge.js").read_text(encoding="utf-8")
    st.html(ASSETS / "about.css")
    st.html(ASSETS / "knowledge.css")
    # Keep SVG and HTML template literals as JS strings during Streamlit sanitization.
    script = re.sub(r"<(?=/?[a-z])", r"\\x3c", script)
    st.html(template + f"<script>{script}</script>", unsafe_allow_javascript=True)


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
