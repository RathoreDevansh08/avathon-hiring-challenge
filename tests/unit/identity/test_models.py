from datetime import UTC, datetime
from uuid import uuid4

import pytest
from pydantic import ValidationError

from knowledge_assistant.identity import (
    AccessContext,
    AccountLocked,
    AuthError,
    AuthSession,
    InvalidCredentials,
    SessionExpired,
    UserNotFound,
)
from knowledge_assistant.identity.models import ACCESS_ITEM_KINDS, person_id_for
from knowledge_assistant.sample_data.vocab import AccessItemKind


def test_access_item_kinds_mirror_the_shared_vocabulary() -> None:
    assert {kind.value for kind in AccessItemKind} == ACCESS_ITEM_KINDS


def test_person_id_format() -> None:
    assert person_id_for("dana.kim") == "person:dana.kim"


@pytest.mark.parametrize("error", [InvalidCredentials, AccountLocked, SessionExpired, UserNotFound])
def test_every_auth_failure_is_an_auth_error(error: type[AuthError]) -> None:
    assert issubclass(error, AuthError)


def test_auth_session_repr_hides_the_raw_token() -> None:
    raw = "raw-value-that-must-not-leak"
    session = AuthSession(token=raw, user_id=uuid4(), expires_at=datetime.now(UTC))

    assert raw not in repr(session)
    assert raw not in str(session)
    assert session.token == raw


def test_access_context_is_immutable() -> None:
    ctx = AccessContext(
        user_id=uuid4(),
        username="dana.kim",
        person_id="person:dana.kim",
        display_name="Dana Kim",
        team_ids=frozenset({"grid-ops"}),
        access_item_ids=frozenset({"teams:grid-ops"}),
    )

    with pytest.raises(ValidationError):
        ctx.username = "someone.else"
