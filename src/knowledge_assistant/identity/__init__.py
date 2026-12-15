"""Username/password auth, sessions and the user -> access-item ACL. See spec/SPEC-identity.md."""

from knowledge_assistant.identity.api import (
    AccessContext,
    AccountLocked,
    AuthError,
    AuthProvider,
    AuthSession,
    InvalidCredentials,
    SessionExpired,
    UserView,
    authenticate,
    get_access_context,
    list_users,
    logout,
    resolve_session,
    seed,
)

__all__ = [
    "AccessContext",
    "AccountLocked",
    "AuthError",
    "AuthProvider",
    "AuthSession",
    "InvalidCredentials",
    "SessionExpired",
    "UserView",
    "authenticate",
    "get_access_context",
    "list_users",
    "logout",
    "resolve_session",
    "seed",
]
