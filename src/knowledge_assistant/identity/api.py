"""Public API of the identity module (spec/SPEC-identity.md).

The module-level functions use a process-wide `IdentityService` built lazily from the platform
engine and the system clock. Tests and callers that need injection construct `IdentityService`
(or `PasswordAuthProvider`) themselves.
"""

from functools import lru_cache
from pathlib import Path
from uuid import UUID

from knowledge_assistant.identity.models import (
    AccessContext,
    AccountLocked,
    AuthError,
    AuthProvider,
    AuthSession,
    InvalidCredentials,
    SessionExpired,
    UserNotFound,
    UserView,
)
from knowledge_assistant.identity.passwords import PasswordPolicyError
from knowledge_assistant.identity.provider import PasswordAuthProvider
from knowledge_assistant.identity.seed_files import SeedError, load_identity_seed
from knowledge_assistant.identity.service import IdentityService
from knowledge_assistant.platform import get_engine

__all__ = [
    "AccessContext",
    "AccountLocked",
    "AuthError",
    "AuthProvider",
    "AuthSession",
    "IdentityService",
    "InvalidCredentials",
    "PasswordAuthProvider",
    "PasswordPolicyError",
    "SeedError",
    "SessionExpired",
    "UserNotFound",
    "UserView",
    "authenticate",
    "get_access_context",
    "list_users",
    "logout",
    "resolve_session",
    "seed",
]


@lru_cache(maxsize=1)
def default_service() -> IdentityService:
    """Process-wide service on `platform.get_engine()` (no connection opened until first use)."""
    return IdentityService(get_engine())


def authenticate(username: str, password: str) -> AuthSession:
    return default_service().authenticate(username, password)


def resolve_session(token: str) -> AccessContext:
    """Validate a token (sliding 8 h TTL) and return the caller's AccessContext."""
    return default_service().resolve_session(token)


def logout(token: str) -> None:
    default_service().logout(token)


def get_access_context(user_id: UUID) -> AccessContext:
    return default_service().get_access_context(user_id)


def list_users() -> list[UserView]:
    return default_service().list_users()


def seed(seed_root: Path, *, password: str) -> None:
    """Upsert teams, users, access items and user->access-item grants from data/seed."""
    default_service().seed(load_identity_seed(seed_root), password=password)
