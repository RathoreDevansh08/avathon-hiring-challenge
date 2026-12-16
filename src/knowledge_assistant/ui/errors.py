"""Turn module exceptions into user-safe messages with a trace id. No stack traces in the page.

`SessionExpired` is never swallowed here: it propagates to the app gate, which sends the user
back to the login page.
"""

import logging
from collections.abc import Callable
from uuid import UUID

import streamlit as st
from pydantic import ValidationError

from knowledge_assistant import agent_workflow, identity, retrieval, sessions, telemetry

_log = logging.getLogger(__name__)

GENERIC_LOGIN_ERROR = "Invalid username or password."
LOCKED_MESSAGE = (
    "This account is temporarily locked after too many failed sign-in attempts. "
    "Please wait a few minutes and try again."
)
EXPIRED_MESSAGE = "Your session has expired. Please sign in again."


def user_message(exc: BaseException) -> str:
    """A message that is safe to show: no internals, ids of other users or stack traces."""
    if isinstance(exc, identity.AccountLocked):
        return LOCKED_MESSAGE
    if isinstance(exc, identity.SessionExpired):
        return EXPIRED_MESSAGE
    if isinstance(exc, identity.AuthError):
        return GENERIC_LOGIN_ERROR
    if isinstance(exc, sessions.SessionNotFound):
        return "That session doesn't exist or isn't shared with you."
    if isinstance(exc, sessions.NotSessionOwner):
        return "Only the owner of this session can change it."
    if isinstance(exc, agent_workflow.ThreadNotFound):
        return "That summary run isn't available."
    if isinstance(exc, retrieval.RetrievalError):
        return "Search failed. Please try again in a moment."
    if isinstance(exc, ValidationError):
        fields = sorted({".".join(str(p) for p in err["loc"]) or "input" for err in exc.errors()})
        return "Some input is invalid: " + ", ".join(fields) + "."
    return "Something went wrong. Please try again."


def show_error(exc: BaseException, trace_id: UUID | None) -> None:
    reference = f" (trace id: `{trace_id}`)" if trace_id else ""
    st.error(user_message(exc) + reference, icon=":material/error:")


def safe_call[T](action: str, fn: Callable[[], T], *, user_id: str | None = None) -> T | None:
    """Run one module call inside a telemetry trace; on failure show a safe error and return None.

    `SessionExpired` is re-raised so the app gate can redirect to login.
    """
    trace_id: UUID | None = None
    try:
        with telemetry.trace(f"ui.{action}", user_id=user_id) as trace_ctx:
            trace_id = trace_ctx.trace_id
            return fn()
    except identity.SessionExpired:
        raise
    except Exception as exc:
        _log.warning("ui action failed", extra={"action": action, "error": type(exc).__name__})
        show_error(exc, trace_id)
        return None
