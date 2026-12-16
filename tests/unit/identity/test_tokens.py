import base64
import hashlib
from datetime import UTC, datetime, timedelta

from knowledge_assistant.identity.tokens import (
    SESSION_TTL,
    TOKEN_BYTES,
    hash_token,
    is_session_live,
    new_token,
    session_expiry,
)

T0 = datetime(2026, 3, 1, 9, 0, tzinfo=UTC)


def test_token_carries_32_random_bytes() -> None:
    token = new_token()
    raw = base64.urlsafe_b64decode(token + "=" * (-len(token) % 4))

    assert TOKEN_BYTES == 32
    assert len(raw) == 32


def test_tokens_are_unique() -> None:
    assert len({new_token() for _ in range(200)}) == 200


def test_hash_is_hex_sha256_and_differs_from_the_token() -> None:
    token = new_token()

    digest = hash_token(token)

    assert digest == hashlib.sha256(token.encode()).hexdigest()
    assert len(digest) == 64
    assert token not in digest


def test_hash_is_deterministic_and_collision_free_for_distinct_tokens() -> None:
    token = new_token()

    assert hash_token(token) == hash_token(token)
    assert hash_token(token) != hash_token(new_token())


def test_sessions_live_for_eight_hours_from_last_use() -> None:
    assert timedelta(hours=8) == SESSION_TTL
    assert session_expiry(T0) == T0 + timedelta(hours=8)


def test_session_liveness() -> None:
    expires = T0 + SESSION_TTL

    assert is_session_live(expires, None, T0)
    assert not is_session_live(expires, None, expires)
    assert not is_session_live(expires, T0, T0 + timedelta(minutes=1))
