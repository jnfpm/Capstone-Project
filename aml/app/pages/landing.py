"""Public cover page. The login form still handles the analyst selection."""

import base64

import streamlit as st
from styles import ASSETS, HEADER_ICON_PATH


def open_login() -> None:
    # This only changes the page. It never signs anyone in.
    st.session_state.show_login = True


def step(title: str, description: str, path: str) -> str:
    """Draw a small line icon for each step without loading an external icon library."""
    icon = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none"
        stroke="#6b3fde" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">
        <path d="{path}"/></svg>"""
    data = base64.b64encode(icon.encode()).decode("ascii")
    return f"""
        <li>
            <img src="data:image/svg+xml;base64,{data}" alt="">
            <h3>{title}</h3>
            <p>{description}</p>
        </li>
    """


steps = [
    step(
        "Detect",
        "A machine learning model flags unusual transactions for review.",
        "M2 12h5l3-8 4 16 3-8h5",
    ),
    step(
        "Investigate",
        "Two AI agents independently examine the transaction history and relevant regulations.",
        "M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0Zm-2 5 6 6",
    ),
    step(
        "Debate",
        "The agents challenge each other’s arguments. The Mediator checks them against the evidence.",
        "M14 12H7l-4 3V4h11z M17 9h4v11l-4-3h-7v-2",
    ),
    step(
        "Decide",
        "A human analyst reviews the findings and decides what to do next.",
        "M13 7a4 4 0 1 1-8 0 4 4 0 0 1 8 0ZM2 21v-2a5 5 0 0 1 5-5h4 M13 17l3 3 6-7",
    ),
]

logo = base64.b64encode(HEADER_ICON_PATH.read_bytes()).decode("ascii")
network = base64.b64encode((ASSETS / "network.svg").read_bytes()).decode("ascii")
st.html(ASSETS / "landing.css")
# Only local assets go into this HTML. Pointer movement stays in the browser.
st.html(f"""
<div class="clear-cover">
    <div class="cover-header">
        <img src="data:image/png;base64,{logo}" alt="">
        CLEAR
    </div>
    <div class="cover-intro">
        <p class="cover-label">AI-powered anti-money laundering</p>
        <h1>Beyond alerts. <span>Towards clarity.</span></h1>
    </div>
    <div class="cover-art" aria-hidden="true">
        <img src="data:image/svg+xml;base64,{network}" alt="">
    </div>
    <button class="cover-discover" type="button" aria-controls="clear-about">
        Discover CLEAR <span aria-hidden="true">↓</span>
    </button>
</div>
<section id="clear-about" tabindex="-1" aria-labelledby="clear-about-title">
    <h2 id="clear-about-title">About CLEAR</h2>
    <p>CLEAR combines machine learning and AI-driven debate to help financial crime
    analysts investigate suspicious transactions, challenge assumptions and make
    informed decisions.</p>
    <h2 id="clear-steps-title">How it works</h2>
    <ol aria-labelledby="clear-steps-title">{"".join(steps)}</ol>
</section>
<script>{(ASSETS / "landing.js").read_text(encoding="utf-8")}</script>
""", unsafe_allow_javascript=True)
st.button("Sign In →", type="primary", key="cover_sign_in", on_click=open_login)
