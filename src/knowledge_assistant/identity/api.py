"""Public API of the identity module (spec/SPEC-identity.md). CONTRACT: stubs until implemented."""

from datetime import datetime
from pathlib import Path
from typing import Protocol
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class AccessContext(BaseModel):
    """Who is asking and what they may see. Passed explicitly to every ACL decision."""

    model_config = ConfigDict(frozen=True)

    user_id: UUID
    username: str
    person_id: str  # "person:<username>", resolves "me / my" in queries
    display_name: str
    team_ids: frozenset[str]
    access_item_ids: frozenset[str]


class AuthSession(BaseModel):
    model_config = ConfigDict(frozen=True)

    token: str  # raw token: returned to the client once, never stored (only its SHA-256)
    user_id: UUID
    expires_at: datetime


class UserView(BaseModel):
    user_id: UUID
    username: str
    display_name: str
    email: str
    team_id: str
    aliases: list[str]


class AuthError(Exception):
    """Base class for authentication failures (messages are safe to show users)."""


class InvalidCredentials(AuthError):
    """Unknown user or wrong password (deliberately indistinguishable)."""


class AccountLocked(AuthError):
    """Too many failed attempts; retry after the lock expires."""


class SessionExpired(AuthError):
    """Token unknown, expired or revoked."""


class AuthProvider(Protocol):
    """Swap point for SSO/OIDC later."""

    def authenticate(self, username: str, password: str) -> AuthSession: ...


def authenticate(username: str, password: str) -> AuthSession:
    raise NotImplementedError("contract stub: implemented by the identity module")


def resolve_session(token: str) -> AccessContext:
    """Validate a token (sliding 8 h TTL) and return the caller's AccessContext."""
    raise NotImplementedError("contract stub: implemented by the identity module")


def logout(token: str) -> None:
    raise NotImplementedError("contract stub: implemented by the identity module")


def get_access_context(user_id: UUID) -> AccessContext:
    raise NotImplementedError("contract stub: implemented by the identity module")


def list_users() -> list[UserView]:
    raise NotImplementedError("contract stub: implemented by the identity module")


def seed(seed_root: Path, *, password: str) -> None:
    """Upsert teams, users, access items and user->access-item grants from data/seed."""
    raise NotImplementedError("contract stub: implemented by the identity module")
