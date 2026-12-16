"""Value objects and exceptions that cross the identity module boundary (re-exported by api.py)."""

from datetime import datetime
from typing import Protocol
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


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

    # Raw token: returned to the client once, never stored (only its SHA-256). Hidden from repr
    # so it can't leak into logs or tracebacks.
    token: str = Field(repr=False)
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


class UserNotFound(AuthError):
    """No active user with the given id (raised by `get_access_context`)."""


class AuthProvider(Protocol):
    """Swap point for SSO/OIDC later."""

    def authenticate(self, username: str, password: str) -> AuthSession: ...


INVALID_CREDENTIALS_MESSAGE = "Invalid username or password."
ACCOUNT_LOCKED_MESSAGE = "Too many failed sign-in attempts. Try again later."
SESSION_EXPIRED_MESSAGE = "Your session has expired. Please sign in again."
USER_NOT_FOUND_MESSAGE = "Unknown or inactive user."

# Mirror of `sample_data.vocab.AccessItemKind` and of the `identity.access_item_kind` enum.
# identity and sample_data are independent siblings in the capability map, so it can't import it.
ACCESS_ITEM_KINDS = frozenset(
    {
        "email_group",
        "teams_channel",
        "meeting",
        "github_repo",
        "sharepoint_folder",
        "confluence_space",
    }
)


def person_id_for(username: str) -> str:
    """Canonical person id of a user, used by ingestion's people registry and "me / my"."""
    return f"person:{username}"
