"""Session tokens: 32 random bytes for the client, only the SHA-256 digest is stored."""

import hashlib
import secrets
from datetime import datetime, timedelta

TOKEN_BYTES = 32
SESSION_TTL = timedelta(hours=8)


def new_token() -> str:
    """A fresh URL-safe token carrying 32 bytes of CSPRNG entropy."""
    return secrets.token_urlsafe(TOKEN_BYTES)


def hash_token(token: str) -> str:
    """Hex SHA-256 of the token: what `identity.auth_sessions.token_hash` stores."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def session_expiry(now: datetime) -> datetime:
    """Expiry for a session created or used at `now` (sliding TTL)."""
    return now + SESSION_TTL


def is_session_live(expires_at: datetime, revoked_at: datetime | None, now: datetime) -> bool:
    return revoked_at is None and expires_at > now
