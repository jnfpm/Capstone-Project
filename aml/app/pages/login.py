"""Sign in to CLEAR using the analyst's MongoDB account."""

import base64
import os
from html import escape
from urllib.parse import quote

import auth
import streamlit as st
from styles import ASSETS, HEADER_ICON_PATH

email = os.getenv("CLEAR_FEEDBACK_EMAIL", "").strip() or "clearsupportcenter@gmail.com"
subject = quote("CLEAR password reset request")
body = quote("Hello CLEAR team,\n\nPlease help me reset my password.\nUsername: ")
support = f"mailto:{quote(email, safe='@.+-_')}?subject={subject}&body={body}"
logo = base64.b64encode(HEADER_ICON_PATH.read_bytes()).decode("ascii")

st.html(ASSETS / "login.css")
st.html(f'<div class="login-brand"><img src="data:image/png;base64,{logo}" alt="">CLEAR</div>')
st.button("← Back to home", key="back_home", type="tertiary", on_click=st.session_state.clear)

with st.container(key="login_panel"):
    st.html("<h1>Welcome back</h1><p>Sign in to your analyst workspace.</p>")
    with st.form("sign_in", border=False, clear_on_submit=True):
        username = st.text_input(
            "Username",
            placeholder="Enter your username",
            autocomplete="username",
        )
        password = st.text_input(
            "Password",
            type="password",
            placeholder="Enter your password",
            autocomplete="current-password",
        )
        st.html(f'<a class="reset-link" href="{escape(support)}">Forgot password?</a>')
        status = st.empty()
        submitted = st.form_submit_button("Sign In", type="primary", width="stretch")
    if submitted:
        if not username.strip() or not password:
            status.warning("Enter your username and password.")
        else:
            # Keep feedback visible near the button while the server checks the password.
            status.info("Signing in…")
            try:
                signed_in = auth.sign_in(username, password)
            except auth.AuthenticationUnavailable:
                status.error("Sign-in is temporarily unavailable. Please try again later.")
            else:
                if signed_in:
                    status.success("Signed in. Opening Alerts…")
                    st.rerun()
                status.error("Invalid username or password. Please try again.")
