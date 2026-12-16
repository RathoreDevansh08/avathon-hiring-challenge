"""sessions: search sessions, queries, files and the popular-searches view

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-15
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Statements run in order on upgrade; DOWNGRADE drops everything in reverse.
UPGRADE = (
    "CREATE TYPE sessions.visibility AS ENUM ('private', 'public')",
    """
    CREATE TABLE IF NOT EXISTS sessions.search_sessions (
        id            uuid PRIMARY KEY,
        owner_user_id uuid NOT NULL,
        owner_name    text NOT NULL,
        title         text NULL CHECK (title IS NULL OR char_length(title) BETWEEN 1 AND 200),
        visibility    sessions.visibility NOT NULL DEFAULT 'private',
        created_at    timestamptz NOT NULL DEFAULT now(),
        updated_at    timestamptz NOT NULL DEFAULT now(),
        archived_at   timestamptz NULL
    )
    """,
    # Keyset pagination: own history and public feed, newest first.
    """
    CREATE INDEX IF NOT EXISTS ix_search_sessions_owner_keyset
        ON sessions.search_sessions (owner_user_id, updated_at DESC, id DESC)
        WHERE archived_at IS NULL
    """,
    """
    CREATE INDEX IF NOT EXISTS ix_search_sessions_public_keyset
        ON sessions.search_sessions (updated_at DESC, id DESC)
        WHERE visibility = 'public' AND archived_at IS NULL
    """,
    """
    CREATE TABLE IF NOT EXISTS sessions.session_queries (
        id               uuid PRIMARY KEY,
        session_id       uuid NOT NULL
                         REFERENCES sessions.search_sessions (id) ON DELETE CASCADE,
        ord              integer NOT NULL CHECK (ord >= 1),
        query            text NOT NULL,
        mode             text NOT NULL,
        filters          jsonb NOT NULL DEFAULT '{}'::jsonb,
        result_doc_ids   text[] NOT NULL DEFAULT '{}',
        agent_thread_id  text NULL,
        answer_text      text NULL,
        citation_doc_ids text[] NOT NULL DEFAULT '{}',
        created_at       timestamptz NOT NULL DEFAULT now(),
        CONSTRAINT uq_session_queries_session_ord UNIQUE (session_id, ord)
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_session_queries_created_at ON sessions.session_queries "
    "(created_at)",
    """
    CREATE TABLE IF NOT EXISTS sessions.session_files (
        id          uuid PRIMARY KEY,
        session_id  uuid NOT NULL REFERENCES sessions.search_sessions (id) ON DELETE CASCADE,
        doc_id      text NOT NULL,
        filename    text NOT NULL,
        uploaded_by uuid NOT NULL,
        uploaded_at timestamptz NOT NULL DEFAULT now(),
        CONSTRAINT uq_session_files_session_doc UNIQUE (session_id, doc_id)
    )
    """,
    # Normalized query text (lowercased, whitespace-collapsed) from public sessions, last 30 days.
    """
    CREATE MATERIALIZED VIEW IF NOT EXISTS sessions.mv_popular_searches AS
    SELECT lower(btrim(regexp_replace(q.query, '\\s+', ' ', 'g'))) AS query,
           count(*)::integer                                       AS count,
           max(q.created_at)                                       AS last_used
      FROM sessions.session_queries q
      JOIN sessions.search_sessions s ON s.id = q.session_id
     WHERE s.visibility = 'public'
       AND s.archived_at IS NULL
       AND q.created_at >= now() - interval '30 days'
     GROUP BY 1
    WITH DATA
    """,
    # A unique index is required by REFRESH MATERIALIZED VIEW CONCURRENTLY.
    "CREATE UNIQUE INDEX IF NOT EXISTS ux_mv_popular_searches_query "
    "ON sessions.mv_popular_searches (query)",
    """
    CREATE TABLE IF NOT EXISTS sessions.mv_refresh_log (
        view_name    text PRIMARY KEY,
        refreshed_at timestamptz NOT NULL
    )
    """,
    "INSERT INTO sessions.mv_refresh_log (view_name, refreshed_at) "
    "VALUES ('mv_popular_searches', '-infinity') ON CONFLICT (view_name) DO NOTHING",
    """
    CREATE OR REPLACE FUNCTION sessions.refresh_popular_searches() RETURNS void
    LANGUAGE plpgsql AS $$
    BEGIN
        REFRESH MATERIALIZED VIEW CONCURRENTLY sessions.mv_popular_searches;
        INSERT INTO sessions.mv_refresh_log (view_name, refreshed_at)
        VALUES ('mv_popular_searches', now())
        ON CONFLICT (view_name) DO UPDATE SET refreshed_at = EXCLUDED.refreshed_at;
    END;
    $$
    """,
    # Refreshes only when the last refresh is older than max_age; returns whether it refreshed.
    """
    CREATE OR REPLACE FUNCTION sessions.refresh_popular_searches_if_stale(max_age interval)
    RETURNS boolean
    LANGUAGE plpgsql AS $$
    DECLARE
        last_refresh timestamptz;
    BEGIN
        SELECT refreshed_at INTO last_refresh
          FROM sessions.mv_refresh_log
         WHERE view_name = 'mv_popular_searches';
        IF last_refresh IS NOT NULL AND last_refresh >= now() - max_age THEN
            RETURN false;
        END IF;
        PERFORM sessions.refresh_popular_searches();
        RETURN true;
    END;
    $$
    """,
)

DOWNGRADE = (
    "DROP FUNCTION IF EXISTS sessions.refresh_popular_searches_if_stale(interval)",
    "DROP FUNCTION IF EXISTS sessions.refresh_popular_searches()",
    "DROP TABLE IF EXISTS sessions.mv_refresh_log",
    "DROP MATERIALIZED VIEW IF EXISTS sessions.mv_popular_searches",
    "DROP TABLE IF EXISTS sessions.session_files",
    "DROP TABLE IF EXISTS sessions.session_queries",
    "DROP TABLE IF EXISTS sessions.search_sessions",
    "DROP TYPE IF EXISTS sessions.visibility",
)


def upgrade() -> None:
    for statement in UPGRADE:
        op.execute(statement)


def downgrade() -> None:
    for statement in DOWNGRADE:
        op.execute(statement)
