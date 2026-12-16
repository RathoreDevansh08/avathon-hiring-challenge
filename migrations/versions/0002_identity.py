"""identity: teams, users, access items, grants, auth sessions and login events

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-15
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Frozen copy of `sample_data.vocab.AccessItemKind` at the time of this migration. Migrations
# never import application code: a later vocabulary change needs a new migration.
ACCESS_ITEM_KINDS = (
    "email_group",
    "teams_channel",
    "meeting",
    "github_repo",
    "sharepoint_folder",
    "confluence_space",
)

_KIND_VALUES = ", ".join(f"'{kind}'" for kind in ACCESS_ITEM_KINDS)

UPGRADE_STATEMENTS = (
    f"CREATE TYPE identity.access_item_kind AS ENUM ({_KIND_VALUES})",
    """
    CREATE TABLE identity.teams (
        id   uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        slug text NOT NULL UNIQUE,
        name text NOT NULL
    )
    """,
    """
    CREATE TABLE identity.users (
        id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        username        citext NOT NULL UNIQUE,
        display_name    text NOT NULL,
        email           citext NOT NULL UNIQUE,
        aliases         text[] NOT NULL DEFAULT '{}',
        team_id         uuid NOT NULL REFERENCES identity.teams (id),
        password_hash   text NOT NULL,
        is_active       boolean NOT NULL DEFAULT true,
        failed_attempts integer NOT NULL DEFAULT 0 CHECK (failed_attempts >= 0),
        locked_until    timestamptz,
        created_at      timestamptz NOT NULL DEFAULT now(),
        last_login_at   timestamptz
    )
    """,
    "CREATE INDEX ix_users_team_id ON identity.users (team_id)",
    """
    CREATE TABLE identity.access_items (
        id      text PRIMARY KEY,
        kind    identity.access_item_kind NOT NULL,
        name    text NOT NULL,
        team_id uuid REFERENCES identity.teams (id)
    )
    """,
    """
    CREATE TABLE identity.user_access_items (
        user_id        uuid NOT NULL REFERENCES identity.users (id) ON DELETE CASCADE,
        access_item_id text NOT NULL REFERENCES identity.access_items (id) ON DELETE CASCADE,
        granted_at     timestamptz NOT NULL DEFAULT now(),
        PRIMARY KEY (user_id, access_item_id)
    )
    """,
    "CREATE INDEX ix_user_access_items_item ON identity.user_access_items (access_item_id)",
    """
    CREATE TABLE identity.auth_sessions (
        id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        user_id    uuid NOT NULL REFERENCES identity.users (id) ON DELETE CASCADE,
        token_hash char(64) NOT NULL UNIQUE,
        created_at timestamptz NOT NULL DEFAULT now(),
        expires_at timestamptz NOT NULL,
        revoked_at timestamptz
    )
    """,
    "CREATE INDEX ix_auth_sessions_user_id ON identity.auth_sessions (user_id)",
    """
    CREATE TABLE identity.login_events (
        id                 bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        username_attempted text NOT NULL,
        user_id            uuid REFERENCES identity.users (id) ON DELETE SET NULL,
        success            boolean NOT NULL,
        reason             text NOT NULL,
        created_at         timestamptz NOT NULL DEFAULT now()
    )
    """,
    "CREATE INDEX ix_login_events_user_created ON identity.login_events (user_id, created_at)",
)

DOWNGRADE_STATEMENTS = (
    "DROP TABLE IF EXISTS identity.login_events",
    "DROP TABLE IF EXISTS identity.auth_sessions",
    "DROP TABLE IF EXISTS identity.user_access_items",
    "DROP TABLE IF EXISTS identity.access_items",
    "DROP TABLE IF EXISTS identity.users",
    "DROP TABLE IF EXISTS identity.teams",
    "DROP TYPE IF EXISTS identity.access_item_kind",
)


def upgrade() -> None:
    for statement in UPGRADE_STATEMENTS:
        op.execute(statement)


def downgrade() -> None:
    for statement in DOWNGRADE_STATEMENTS:
        op.execute(statement)
