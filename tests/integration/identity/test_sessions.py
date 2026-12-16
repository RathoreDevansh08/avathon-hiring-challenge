"""Session tokens: AccessContext resolution, sliding 8 h TTL, logout, unknown tokens."""

from collections.abc import Callable
from datetime import timedelta
from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy import text

from knowledge_assistant.identity import IdentityService, SessionExpired, UserNotFound

pytestmark = pytest.mark.integration


def test_resolve_session_returns_the_users_access_context(
    service: IdentityService, make_user: Callable[..., Any]
) -> None:
    user = make_user(n_items=3)
    session = service.authenticate(user.username, user.password)

    ctx = service.resolve_session(session.token)

    assert ctx.user_id == user.user_id
    assert ctx.username == user.username
    assert ctx.person_id == f"person:{user.username}"
    assert ctx.team_ids == frozenset({user.team_slug})
    assert ctx.access_item_ids == user.access_item_ids


def test_session_slides_forward_on_activity(
    service: IdentityService, make_user: Callable[..., Any], clock: Any
) -> None:
    user = make_user()
    session = service.authenticate(user.username, user.password)

    for _ in range(3):  # 21 h in total, never idle for 8 h
        clock.advance(timedelta(hours=7))
        assert service.resolve_session(session.token).user_id == user.user_id

    with service.engine.connect() as conn:
        expires_at = conn.execute(
            text("SELECT expires_at FROM identity.auth_sessions WHERE user_id = :id"),
            {"id": user.user_id},
        ).scalar_one()
    assert expires_at == clock.now + timedelta(hours=8)


def test_idle_session_expires_after_eight_hours(
    service: IdentityService, make_user: Callable[..., Any], clock: Any
) -> None:
    user = make_user()
    session = service.authenticate(user.username, user.password)

    clock.advance(timedelta(hours=8))

    with pytest.raises(SessionExpired):
        service.resolve_session(session.token)


def test_logout_revokes_the_session(
    service: IdentityService, make_user: Callable[..., Any]
) -> None:
    user = make_user()
    session = service.authenticate(user.username, user.password)

    service.logout(session.token)

    with pytest.raises(SessionExpired):
        service.resolve_session(session.token)
    service.logout(session.token)  # idempotent


def test_logout_only_revokes_that_session(
    service: IdentityService, make_user: Callable[..., Any]
) -> None:
    user = make_user()
    first = service.authenticate(user.username, user.password)
    second = service.authenticate(user.username, user.password)

    service.logout(first.token)

    assert service.resolve_session(second.token).user_id == user.user_id


def test_unknown_token_is_expired(service: IdentityService) -> None:
    with pytest.raises(SessionExpired):
        service.resolve_session("not-a-token-anyone-was-given")


def test_deactivated_user_loses_their_sessions(
    service: IdentityService, make_user: Callable[..., Any]
) -> None:
    user = make_user()
    session = service.authenticate(user.username, user.password)
    with service.engine.begin() as conn:
        conn.execute(
            text("UPDATE identity.users SET is_active = false WHERE id = :id"),
            {"id": user.user_id},
        )

    with pytest.raises(SessionExpired):
        service.resolve_session(session.token)


def test_get_access_context_matches_grants(
    service: IdentityService, make_user: Callable[..., Any]
) -> None:
    user = make_user(n_items=1)

    ctx = service.get_access_context(user.user_id)

    assert ctx.access_item_ids == user.access_item_ids


def test_get_access_context_for_unknown_user(service: IdentityService) -> None:
    with pytest.raises(UserNotFound):
        service.get_access_context(uuid4())
