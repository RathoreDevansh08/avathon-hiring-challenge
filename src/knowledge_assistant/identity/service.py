"""Identity business logic: login with lockout, sessions, access contexts.

`IdentityService` takes its engine, clock and hasher as arguments so tests can inject a fake
clock and a test database. Raw passwords and raw tokens are never logged or stored.
"""

from collections.abc import Callable
from datetime import UTC, datetime
from uuid import UUID

import structlog
from sqlalchemy import Connection, Engine

from knowledge_assistant.identity import repository as repo
from knowledge_assistant.identity.models import (
    ACCOUNT_LOCKED_MESSAGE,
    INVALID_CREDENTIALS_MESSAGE,
    SESSION_EXPIRED_MESSAGE,
    USER_NOT_FOUND_MESSAGE,
    AccessContext,
    AccountLocked,
    AuthError,
    AuthSession,
    InvalidCredentials,
    SessionExpired,
    UserNotFound,
    UserView,
    person_id_for,
)
from knowledge_assistant.identity.passwords import (
    PasswordHashing,
    after_failure,
    check_password_policy,
    is_locked,
)
from knowledge_assistant.identity.seed_files import IdentitySeed
from knowledge_assistant.identity.tokens import (
    hash_token,
    is_session_live,
    new_token,
    session_expiry,
)

Clock = Callable[[], datetime]

log = structlog.get_logger(__name__)


def utc_now() -> datetime:
    return datetime.now(UTC)


class IdentityService:
    def __init__(
        self,
        engine: Engine,
        *,
        clock: Clock = utc_now,
        hashing: PasswordHashing | None = None,
    ) -> None:
        self._engine = engine
        self._clock = clock
        self._hashing = hashing or PasswordHashing()

    @property
    def engine(self) -> Engine:
        return self._engine

    @property
    def hashing(self) -> PasswordHashing:
        return self._hashing

    def now(self) -> datetime:
        return self._clock()

    # --- login ---------------------------------------------------------------------------------

    def authenticate(self, username: str, password: str) -> AuthSession:
        """Verify credentials and open a session.

        Raises `InvalidCredentials` (same message for unknown user, wrong password and inactive
        account) or `AccountLocked`. Every attempt is recorded in `identity.login_events`; the
        outcome is committed before the exception is raised.
        """
        now = self._clock()
        outcome: AuthSession | AuthError = InvalidCredentials(INVALID_CREDENTIALS_MESSAGE)
        with self._engine.begin() as conn:
            creds = repo.lock_credentials(conn, username)
            if creds is None:
                self._hashing.verify_dummy(password)  # equalize timing with a real verification
                reason, user_id = "unknown_user", None
            elif is_locked(creds.locked_until, now):
                reason, user_id = "locked", creds.user_id
                outcome = AccountLocked(ACCOUNT_LOCKED_MESSAGE)
            elif not self._hashing.verify(creds.password_hash, password):
                reason, user_id = "wrong_password", creds.user_id
                state = after_failure(creds.failed_attempts, now)
                repo.set_lockout(
                    conn,
                    creds.user_id,
                    failed_attempts=state.failed_attempts,
                    locked_until=state.locked_until,
                )
                if state.locked_until is not None:
                    reason = "wrong_password_locked"
            elif not creds.is_active:
                reason, user_id = "inactive", creds.user_id
            else:
                reason, user_id = "ok", creds.user_id
                rehash = (
                    self._hashing.hash(password)
                    if self._hashing.needs_rehash(creds.password_hash)
                    else None
                )
                repo.record_login_success(conn, creds.user_id, now=now, new_password_hash=rehash)
                outcome = self._open_session(conn, creds.user_id, now)

            repo.insert_login_event(
                conn,
                username_attempted=username,
                user_id=user_id,
                success=isinstance(outcome, AuthSession),
                reason=reason,
                now=now,
            )

        log.info(
            "identity.login",
            success=isinstance(outcome, AuthSession),
            reason=reason,
            user_id=str(user_id) if user_id else None,
        )
        if isinstance(outcome, AuthSession):
            return outcome
        raise outcome

    # --- sessions ------------------------------------------------------------------------------

    def _open_session(self, conn: Connection, user_id: UUID, now: datetime) -> AuthSession:
        token = new_token()
        expires_at = session_expiry(now)
        repo.insert_session(
            conn, user_id=user_id, token_hash=hash_token(token), now=now, expires_at=expires_at
        )
        return AuthSession(token=token, user_id=user_id, expires_at=expires_at)

    def resolve_session(self, token: str) -> AccessContext:
        """Validate a token, slide its expiry forward by 8 h, and return the AccessContext."""
        now = self._clock()
        with self._engine.begin() as conn:
            row = repo.lock_session(conn, hash_token(token))
            if (
                row is None
                or not row.user_is_active
                or not is_session_live(row.expires_at, row.revoked_at, now)
            ):
                raise SessionExpired(SESSION_EXPIRED_MESSAGE)
            repo.extend_session(conn, row.session_id, expires_at=session_expiry(now))
            context = self._access_context(conn, row.user_id)
        if context is None:
            raise SessionExpired(SESSION_EXPIRED_MESSAGE)
        return context

    def logout(self, token: str) -> None:
        """Revoke the session. Idempotent: unknown or already revoked tokens are a no-op."""
        with self._engine.begin() as conn:
            repo.revoke_session(conn, hash_token(token), now=self._clock())

    # --- directory / ACL -----------------------------------------------------------------------

    def get_access_context(self, user_id: UUID) -> AccessContext:
        with self._engine.connect() as conn:
            context = self._access_context(conn, user_id)
        if context is None:
            raise UserNotFound(USER_NOT_FOUND_MESSAGE)
        return context

    def list_users(self) -> list[UserView]:
        """Every user (active or not), ordered by username, without credentials."""
        with self._engine.connect() as conn:
            rows = repo.fetch_all_users(conn)
        return [
            UserView(
                user_id=row.user_id,
                username=row.username,
                display_name=row.display_name,
                email=row.email,
                team_id=row.team_slug,
                aliases=row.aliases,
            )
            for row in rows
        ]

    # --- provisioning --------------------------------------------------------------------------

    def create_user(
        self,
        *,
        username: str,
        display_name: str,
        email: str,
        team_slug: str,
        team_name: str,
        password: str,
        aliases: list[str] | None = None,
        access_item_ids: list[str] | None = None,
    ) -> UUID:
        """Create (or update) one user, enforcing the password policy. Mostly for tests/admin."""
        check_password_policy(password)
        password_hash = self._hashing.hash(password)
        with self._engine.begin() as conn:
            team_id = repo.upsert_team(conn, slug=team_slug, name=team_name)
            user_id = repo.upsert_user(
                conn,
                username=username,
                display_name=display_name,
                email=email,
                aliases=aliases or [],
                team_id=team_id,
                password_hash=password_hash,
            )
            if access_item_ids is not None:
                repo.replace_grants(conn, user_id, access_item_ids)
        return user_id

    def seed(self, seed: IdentitySeed, *, password: str) -> None:
        """Upsert teams, access items, users and grants in one transaction.

        Every seeded user gets `password` (hashed per user, own salt). Grants are replaced so they
        match `user_access` exactly; a user without an entry ends up with no grants.
        """
        check_password_policy(password)
        hashes = {user.username: self._hashing.hash(password) for user in seed.users}
        grants = {name.casefold(): items for name, items in seed.user_access.items()}
        with self._engine.begin() as conn:
            team_ids = {
                team.id: repo.upsert_team(conn, slug=team.id, name=team.name) for team in seed.teams
            }
            for item in seed.access_items:
                repo.upsert_access_item(
                    conn,
                    item_id=item.id,
                    kind=item.kind,
                    name=item.name,
                    team_id=team_ids[item.team] if item.team else None,
                )
            for user in seed.users:
                user_id = repo.upsert_user(
                    conn,
                    username=user.username,
                    display_name=user.display_name,
                    email=user.email,
                    aliases=list(user.aliases),
                    team_id=team_ids[user.team],
                    password_hash=hashes[user.username],
                )
                repo.replace_grants(conn, user_id, grants.get(user.username.casefold(), []))
        log.info(
            "identity.seeded",
            teams=len(seed.teams),
            users=len(seed.users),
            access_items=len(seed.access_items),
        )

    @staticmethod
    def _access_context(conn: Connection, user_id: UUID) -> AccessContext | None:
        user = repo.fetch_user(conn, user_id)
        if user is None or not user.is_active:
            return None
        return AccessContext(
            user_id=user.user_id,
            username=user.username,
            person_id=person_id_for(user.username),
            display_name=user.display_name,
            team_ids=frozenset({user.team_slug}),
            access_item_ids=repo.fetch_access_item_ids(conn, user.user_id),
        )
