"""Session gate: every page resolves the token first; an expired session goes back to login."""

import logging

import streamlit as st

from knowledge_assistant import identity
from knowledge_assistant.identity import AccessContext
from knowledge_assistant.ui import state
from knowledge_assistant.ui.errors import EXPIRED_MESSAGE, safe_call

_log = logging.getLogger(__name__)


def current_token() -> str | None:
    token = st.session_state.get(state.AUTH)
    return token if isinstance(token, str) and token else None


def expire() -> None:
    """Forget the user and tell the login page why."""
    state.clear_user_state(st.session_state)
    st.session_state[state.FLASH] = EXPIRED_MESSAGE


def resolve_context() -> AccessContext | None:
    """The caller's AccessContext, or None when there is no valid session.

    On expiry the user state is cleared and a flash message is queued for the login page. On any
    other failure a safe error is shown and None is returned with the token kept.
    """
    token = current_token()
    if token is None:
        return None
    try:
        return safe_call("resolve_session", lambda: identity.resolve_session(token))
    except identity.SessionExpired:
        expire()
        return None


def sign_out() -> None:
    """Button callback: revoke the token and clear the user's state."""
    token = current_token()
    if token is not None:
        try:
            identity.logout(token)
        except Exception as exc:  # logout is best-effort; the local state is cleared regardless
            _log.warning("logout failed", extra={"error": type(exc).__name__})
    state.clear_user_state(st.session_state)
    st.session_state[state.FLASH] = "You have been signed out."
