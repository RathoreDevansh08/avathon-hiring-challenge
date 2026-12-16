"""Login page: username + password -> identity.authenticate. Only the token is kept."""

import streamlit as st

from knowledge_assistant import identity
from knowledge_assistant.ui import state
from knowledge_assistant.ui.errors import safe_call

FORM_KEY = "ka.login.form"
USERNAME_KEY = "ka.login.username"
CREDENTIAL_FIELD_KEY = "ka.login.password"  # cleared on submit by clear_on_submit=True
SUBMIT_KEY = "ka.login.submit"


def render() -> None:
    st.title("Enterprise Knowledge Assistant")
    st.caption("Sign in with your company account.")
    flash = st.session_state.pop(state.FLASH, None)
    if isinstance(flash, str):
        st.info(flash)

    # clear_on_submit wipes both fields after the submit run, so the password never stays
    # in session state.
    with st.form(FORM_KEY, clear_on_submit=True):
        username = st.text_input("Username", key=USERNAME_KEY, autocomplete="username")
        password = st.text_input(
            "Password", type="password", key=CREDENTIAL_FIELD_KEY, autocomplete="current-password"
        )
        submitted = st.form_submit_button("Sign in", type="primary", key=SUBMIT_KEY)

    if submitted:
        _sign_in((username or "").strip(), password or "")


def _sign_in(username: str, password: str) -> None:
    if not username or not password:
        st.warning("Enter your username and password.")
        return
    auth = safe_call("login", lambda: identity.authenticate(username, password))
    if auth is None:
        return
    st.session_state[state.AUTH] = auth.token
    st.rerun()
