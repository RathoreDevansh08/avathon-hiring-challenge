from pydantic import BaseModel, ValidationError

from knowledge_assistant import agent_workflow, identity, retrieval, sessions
from knowledge_assistant.ui import state
from knowledge_assistant.ui.errors import (
    EXPIRED_MESSAGE,
    GENERIC_LOGIN_ERROR,
    LOCKED_MESSAGE,
    user_message,
)


def test_wrong_password_and_unknown_user_get_the_same_generic_message() -> None:
    assert user_message(identity.InvalidCredentials("no such user bob")) == GENERIC_LOGIN_ERROR
    assert user_message(identity.AuthError("wrong password")) == GENERIC_LOGIN_ERROR


def test_lockout_and_expiry_have_clear_messages() -> None:
    assert user_message(identity.AccountLocked()) == LOCKED_MESSAGE
    assert user_message(identity.SessionExpired()) == EXPIRED_MESSAGE


def test_module_errors_never_leak_their_internal_text() -> None:
    internal = "SELECT * FROM docs.documents WHERE secret"
    for exc in (
        retrieval.RetrievalError(internal),
        sessions.SessionNotFound(internal),
        sessions.NotSessionOwner(internal),
        agent_workflow.ThreadNotFound(internal),
        RuntimeError(internal),
    ):
        assert internal not in user_message(exc)


def test_validation_errors_name_only_the_fields() -> None:
    class Model(BaseModel):
        k: int

    try:
        Model.model_validate({"k": "not-a-number"})
    except ValidationError as exc:
        message = user_message(exc)
    assert message == "Some input is invalid: k."


def test_clear_user_state_drops_ka_keys_but_keeps_the_flash_and_foreign_keys() -> None:
    session_state: dict[str, object] = {
        state.AUTH: "t",
        state.QUERY: "q",
        state.FLASH: "bye",
        "other": 1,
    }

    state.clear_user_state(session_state)

    assert session_state == {state.FLASH: "bye", "other": 1}


def test_reset_search_session_keeps_the_login() -> None:
    session_state: dict[str, object] = {state.AUTH: "t", state.SESSION_ID: "s", state.RESULTS: 1}

    state.reset_search_session(session_state)

    assert session_state == {state.AUTH: "t"}
