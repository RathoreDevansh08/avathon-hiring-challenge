"""Login, generic errors, timing equalization, lockout and secret hygiene against Postgres."""

import hashlib
import statistics
import time
from collections.abc import Callable
from datetime import timedelta
from typing import Any

import pytest
from sqlalchemy import Engine, text
from structlog.testing import capture_logs

from knowledge_assistant.identity import (
    AccountLocked,
    AuthError,
    IdentityService,
    InvalidCredentials,
    PasswordAuthProvider,
    PasswordPolicyError,
)

pytestmark = pytest.mark.integration

WRONG = "definitely-not-the-right-one"
DUMP_QUERIES = (
    "SELECT * FROM identity.users",
    "SELECT * FROM identity.auth_sessions",
    "SELECT * FROM identity.login_events",
    "SELECT * FROM identity.teams",
    "SELECT * FROM identity.access_items",
    "SELECT * FROM identity.user_access_items",
)


def _attempt(service: IdentityService, username: str, password: str) -> AuthError:
    with pytest.raises(AuthError) as excinfo:
        service.authenticate(username, password)
    return excinfo.value


def _login_events(engine: Engine, username: str) -> list[tuple[bool, str]]:
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT success, reason FROM identity.login_events "
                "WHERE username_attempted = :u ORDER BY id"
            ),
            {"u": username},
        )
        return [(row.success, row.reason) for row in rows]


def test_correct_credentials_open_a_session(
    service: IdentityService, make_user: Callable[..., Any], clock: Any
) -> None:
    user = make_user()

    session = service.authenticate(user.username, user.password)

    assert session.user_id == user.user_id
    assert session.expires_at == clock.now + timedelta(hours=8)
    assert _login_events(service.engine, user.username) == [(True, "ok")]


def test_username_is_case_insensitive(
    service: IdentityService, make_user: Callable[..., Any]
) -> None:
    user = make_user()

    assert service.authenticate(user.username.upper(), user.password).user_id == user.user_id


def test_unknown_user_and_wrong_password_are_indistinguishable(
    service: IdentityService, make_user: Callable[..., Any]
) -> None:
    user = make_user()

    wrong_password = _attempt(service, user.username, WRONG)
    unknown_user = _attempt(service, "nobody.at.all", WRONG)

    assert type(wrong_password) is type(unknown_user) is InvalidCredentials
    assert str(wrong_password) == str(unknown_user)
    assert wrong_password.args == unknown_user.args


def test_unknown_user_and_wrong_password_take_similar_time(
    service: IdentityService, make_user: Callable[..., Any]
) -> None:
    user = make_user()
    service.hashing.verify_dummy("warm-up")  # build the dummy hash outside the measurement

    def timed(username: str) -> float:
        start = time.perf_counter()
        _attempt(service, username, WRONG)
        return time.perf_counter() - start

    # 4 attempts each stays below the 5-failure lockout for the real user.
    wrong_password = statistics.median(timed(user.username) for _ in range(4))
    unknown_user = statistics.median(timed("nobody.at.all") for _ in range(4))

    assert abs(wrong_password - unknown_user) / max(wrong_password, unknown_user) < 0.20


def test_inactive_user_gets_the_generic_error(
    service: IdentityService, make_user: Callable[..., Any]
) -> None:
    user = make_user()
    with service.engine.begin() as conn:
        conn.execute(
            text("UPDATE identity.users SET is_active = false WHERE id = :id"),
            {"id": user.user_id},
        )

    error = _attempt(service, user.username, user.password)

    assert type(error) is InvalidCredentials


def test_sixth_attempt_is_locked_even_with_the_right_password(
    service: IdentityService, make_user: Callable[..., Any], clock: Any
) -> None:
    user = make_user()
    for _ in range(5):
        assert type(_attempt(service, user.username, WRONG)) is InvalidCredentials

    assert type(_attempt(service, user.username, user.password)) is AccountLocked

    clock.advance(timedelta(minutes=14, seconds=59))
    assert type(_attempt(service, user.username, user.password)) is AccountLocked

    clock.advance(timedelta(seconds=1))
    assert service.authenticate(user.username, user.password).user_id == user.user_id

    reasons = [reason for _, reason in _login_events(service.engine, user.username)]
    assert reasons == ["wrong_password"] * 4 + ["wrong_password_locked", "locked", "locked", "ok"]


def test_success_resets_the_failure_counter(
    service: IdentityService, make_user: Callable[..., Any]
) -> None:
    user = make_user()
    for _ in range(4):
        _attempt(service, user.username, WRONG)
    service.authenticate(user.username, user.password)

    for _ in range(4):
        assert type(_attempt(service, user.username, WRONG)) is InvalidCredentials
    assert service.authenticate(user.username, user.password).user_id == user.user_id


def test_password_policy_applies_at_creation(service: IdentityService) -> None:
    with pytest.raises(PasswordPolicyError):
        service.create_user(
            username="short.pw",
            display_name="Short",
            email="short.pw@avathon.example",
            team_slug="team-short",
            team_name="Short",
            password="x" * 11,
        )


def test_password_auth_provider_delegates(
    service: IdentityService, make_user: Callable[..., Any]
) -> None:
    user = make_user()

    session = PasswordAuthProvider(service).authenticate(user.username, user.password)

    assert session.user_id == user.user_id


def test_no_plaintext_password_or_raw_token_in_db_or_logs(
    service: IdentityService, make_user: Callable[..., Any]
) -> None:
    user = make_user()
    with capture_logs() as logs:
        _attempt(service, user.username, WRONG)
        session = service.authenticate(user.username, user.password)
        service.resolve_session(session.token)
        service.logout(session.token)

    secrets_ = (user.password, WRONG, session.token)
    logged = repr(logs)
    for value in secrets_:
        assert value not in logged

    with service.engine.connect() as conn:
        dump = "\n".join(str(row) for query in DUMP_QUERIES for row in conn.execute(text(query)))
        stored_hash = conn.execute(
            text("SELECT token_hash FROM identity.auth_sessions WHERE user_id = :id"),
            {"id": user.user_id},
        ).scalar_one()
    for value in secrets_:
        assert value not in dump
    assert stored_hash == hashlib.sha256(session.token.encode()).hexdigest()
