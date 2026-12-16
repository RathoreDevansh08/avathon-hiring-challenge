"""`AuthProvider` implementations. Password login today; an OIDC provider can replace it later."""

from knowledge_assistant.identity.models import AuthSession
from knowledge_assistant.identity.service import IdentityService


class PasswordAuthProvider:
    """Username/password login against `identity.users` (satisfies `AuthProvider`)."""

    def __init__(self, service: IdentityService) -> None:
        self._service = service

    def authenticate(self, username: str, password: str) -> AuthSession:
        return self._service.authenticate(username, password)
