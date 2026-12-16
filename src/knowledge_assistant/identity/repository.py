"""SQL for the `identity` schema. The only place in this module that touches the database.

All statements are SQLAlchemy Core with bound parameters; table layout mirrors migration 0002.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import (
    Boolean,
    Column,
    Connection,
    DateTime,
    Integer,
    MetaData,
    Row,
    Select,
    Table,
    Text,
    and_,
    delete,
    func,
    select,
    update,
)
from sqlalchemy.dialects.postgresql import ARRAY, CITEXT, ENUM, insert
from sqlalchemy.dialects.postgresql import UUID as PG_UUID

from knowledge_assistant.identity.models import ACCESS_ITEM_KINDS

SCHEMA = "identity"
metadata = MetaData(schema=SCHEMA)

access_item_kind = ENUM(
    *sorted(ACCESS_ITEM_KINDS), name="access_item_kind", schema=SCHEMA, create_type=False
)

teams = Table(
    "teams",
    metadata,
    Column("id", PG_UUID(as_uuid=True), primary_key=True, server_default=func.gen_random_uuid()),
    Column("slug", Text, nullable=False, unique=True),
    Column("name", Text, nullable=False),
)

users = Table(
    "users",
    metadata,
    Column("id", PG_UUID(as_uuid=True), primary_key=True, server_default=func.gen_random_uuid()),
    Column("username", CITEXT, nullable=False, unique=True),
    Column("display_name", Text, nullable=False),
    Column("email", CITEXT, nullable=False, unique=True),
    Column("aliases", ARRAY(Text), nullable=False),
    Column("team_id", PG_UUID(as_uuid=True), nullable=False),
    Column("password_hash", Text, nullable=False),
    Column("is_active", Boolean, nullable=False),
    Column("failed_attempts", Integer, nullable=False),
    Column("locked_until", DateTime(timezone=True)),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("last_login_at", DateTime(timezone=True)),
)

access_items = Table(
    "access_items",
    metadata,
    Column("id", Text, primary_key=True),
    Column("kind", access_item_kind, nullable=False),
    Column("name", Text, nullable=False),
    Column("team_id", PG_UUID(as_uuid=True)),
)

user_access_items = Table(
    "user_access_items",
    metadata,
    Column("user_id", PG_UUID(as_uuid=True), primary_key=True),
    Column("access_item_id", Text, primary_key=True),
    Column("granted_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
)

auth_sessions = Table(
    "auth_sessions",
    metadata,
    Column("id", PG_UUID(as_uuid=True), primary_key=True, server_default=func.gen_random_uuid()),
    Column("user_id", PG_UUID(as_uuid=True), nullable=False),
    Column("token_hash", Text, nullable=False, unique=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("expires_at", DateTime(timezone=True), nullable=False),
    Column("revoked_at", DateTime(timezone=True)),
)

login_events = Table(
    "login_events",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("username_attempted", Text, nullable=False),
    Column("user_id", PG_UUID(as_uuid=True)),
    Column("success", Boolean, nullable=False),
    Column("reason", Text, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

# login_events.username_attempted is free user input: cap what we keep.
MAX_LOGGED_USERNAME_LENGTH = 256


@dataclass(frozen=True)
class CredentialRow:
    user_id: UUID
    username: str
    password_hash: str
    is_active: bool
    failed_attempts: int
    locked_until: datetime | None


@dataclass(frozen=True)
class SessionRow:
    session_id: UUID
    user_id: UUID
    expires_at: datetime
    revoked_at: datetime | None
    user_is_active: bool


@dataclass(frozen=True)
class UserRow:
    user_id: UUID
    username: str
    display_name: str
    email: str
    team_slug: str
    aliases: list[str]
    is_active: bool


# --- credentials / lockout ---------------------------------------------------------------------


def lock_credentials(conn: Connection, username: str) -> CredentialRow | None:
    """Fetch a user's credential row by username (case-insensitive) and lock it for update."""
    row = conn.execute(
        select(
            users.c.id,
            users.c.username,
            users.c.password_hash,
            users.c.is_active,
            users.c.failed_attempts,
            users.c.locked_until,
        )
        .where(users.c.username == username)
        .with_for_update()
    ).one_or_none()
    if row is None:
        return None
    return CredentialRow(
        user_id=row.id,
        username=row.username,
        password_hash=row.password_hash,
        is_active=row.is_active,
        failed_attempts=row.failed_attempts,
        locked_until=row.locked_until,
    )


def set_lockout(
    conn: Connection, user_id: UUID, *, failed_attempts: int, locked_until: datetime | None
) -> None:
    conn.execute(
        update(users)
        .where(users.c.id == user_id)
        .values(failed_attempts=failed_attempts, locked_until=locked_until)
    )


def record_login_success(
    conn: Connection, user_id: UUID, *, now: datetime, new_password_hash: str | None
) -> None:
    values: dict[str, object] = {"failed_attempts": 0, "locked_until": None, "last_login_at": now}
    if new_password_hash is not None:
        values["password_hash"] = new_password_hash
    conn.execute(update(users).where(users.c.id == user_id).values(**values))


def insert_login_event(
    conn: Connection,
    *,
    username_attempted: str,
    user_id: UUID | None,
    success: bool,
    reason: str,
    now: datetime,
) -> None:
    conn.execute(
        login_events.insert().values(
            username_attempted=username_attempted[:MAX_LOGGED_USERNAME_LENGTH],
            user_id=user_id,
            success=success,
            reason=reason,
            created_at=now,
        )
    )


# --- sessions ----------------------------------------------------------------------------------


def insert_session(
    conn: Connection, *, user_id: UUID, token_hash: str, now: datetime, expires_at: datetime
) -> None:
    conn.execute(
        auth_sessions.insert().values(
            user_id=user_id, token_hash=token_hash, created_at=now, expires_at=expires_at
        )
    )


def lock_session(conn: Connection, token_hash: str) -> SessionRow | None:
    row = conn.execute(
        select(
            auth_sessions.c.id,
            auth_sessions.c.user_id,
            auth_sessions.c.expires_at,
            auth_sessions.c.revoked_at,
            users.c.is_active,
        )
        .join(users, users.c.id == auth_sessions.c.user_id)
        .where(auth_sessions.c.token_hash == token_hash)
        .with_for_update(of=auth_sessions)
    ).one_or_none()
    if row is None:
        return None
    return SessionRow(
        session_id=row.id,
        user_id=row.user_id,
        expires_at=row.expires_at,
        revoked_at=row.revoked_at,
        user_is_active=row.is_active,
    )


def extend_session(conn: Connection, session_id: UUID, *, expires_at: datetime) -> None:
    conn.execute(
        update(auth_sessions).where(auth_sessions.c.id == session_id).values(expires_at=expires_at)
    )


def revoke_session(conn: Connection, token_hash: str, *, now: datetime) -> None:
    conn.execute(
        update(auth_sessions)
        .where(and_(auth_sessions.c.token_hash == token_hash, auth_sessions.c.revoked_at.is_(None)))
        .values(revoked_at=now)
    )


# --- directory / ACL ---------------------------------------------------------------------------


def _select_users() -> Select[Any]:
    return select(
        users.c.id,
        users.c.username,
        users.c.display_name,
        users.c.email,
        teams.c.slug,
        users.c.aliases,
        users.c.is_active,
    ).join(teams, teams.c.id == users.c.team_id)


def _to_user_row(row: Row[Any]) -> UserRow:
    return UserRow(
        user_id=row.id,
        username=row.username,
        display_name=row.display_name,
        email=row.email,
        team_slug=row.slug,
        aliases=list(row.aliases),
        is_active=row.is_active,
    )


def fetch_user(conn: Connection, user_id: UUID) -> UserRow | None:
    row = conn.execute(_select_users().where(users.c.id == user_id)).one_or_none()
    return None if row is None else _to_user_row(row)


def fetch_all_users(conn: Connection) -> list[UserRow]:
    return [_to_user_row(row) for row in conn.execute(_select_users().order_by(users.c.username))]


def fetch_access_item_ids(conn: Connection, user_id: UUID) -> frozenset[str]:
    return frozenset(
        conn.execute(
            select(user_access_items.c.access_item_id).where(user_access_items.c.user_id == user_id)
        ).scalars()
    )


# --- seeding / user creation ------------------------------------------------------------------


def upsert_team(conn: Connection, *, slug: str, name: str) -> UUID:
    stmt = insert(teams).values(slug=slug, name=name)
    stmt = stmt.on_conflict_do_update(index_elements=[teams.c.slug], set_={"name": name})
    team_id: UUID = conn.execute(stmt.returning(teams.c.id)).scalar_one()
    return team_id


def upsert_user(
    conn: Connection,
    *,
    username: str,
    display_name: str,
    email: str,
    aliases: list[str],
    team_id: UUID,
    password_hash: str,
) -> UUID:
    """Insert or update by username. Re-seeding resets the password and clears any lockout."""
    values = {
        "display_name": display_name,
        "email": email,
        "aliases": aliases,
        "team_id": team_id,
        "password_hash": password_hash,
        "is_active": True,
        "failed_attempts": 0,
        "locked_until": None,
    }
    stmt = insert(users).values(username=username, **values)
    stmt = stmt.on_conflict_do_update(index_elements=[users.c.username], set_=values)
    user_id: UUID = conn.execute(stmt.returning(users.c.id)).scalar_one()
    return user_id


def upsert_access_item(
    conn: Connection, *, item_id: str, kind: str, name: str, team_id: UUID | None
) -> None:
    values = {"kind": kind, "name": name, "team_id": team_id}
    stmt = insert(access_items).values(id=item_id, **values)
    conn.execute(stmt.on_conflict_do_update(index_elements=[access_items.c.id], set_=values))


def replace_grants(conn: Connection, user_id: UUID, access_item_ids: Iterable[str]) -> None:
    """Make the user's grants exactly `access_item_ids` (keeps `granted_at` of kept grants)."""
    wanted = sorted(set(access_item_ids))
    conn.execute(
        delete(user_access_items).where(
            and_(
                user_access_items.c.user_id == user_id,
                user_access_items.c.access_item_id.not_in(wanted),
            )
        )
    )
    if wanted:
        conn.execute(
            insert(user_access_items)
            .values([{"user_id": user_id, "access_item_id": item_id} for item_id in wanted])
            .on_conflict_do_nothing()
        )
