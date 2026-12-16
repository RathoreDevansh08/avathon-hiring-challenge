"""SQL for the `sessions` schema. The only module code that touches the database.

All statements use bound parameters; functions take an open Connection so the service controls
transactions.
"""

import json
from datetime import datetime, timedelta
from uuid import UUID

from sqlalchemy import Connection, text

from knowledge_assistant.sessions.records import FileRow, PopularRow, QueryRow, SessionRow

# Statements are complete literals (no string building), so every value is a bound parameter.
_SELECT_SESSION = """
SELECT s.id, s.owner_user_id, s.owner_name, s.title, s.visibility::text AS visibility,
       s.created_at, s.updated_at, s.archived_at,
       (SELECT count(*) FROM sessions.session_queries q WHERE q.session_id = s.id)::integer
           AS query_count
  FROM sessions.search_sessions s
 WHERE s.id = :id
"""

_SELECT_SESSION_FOR_UPDATE = """
SELECT s.id, s.owner_user_id, s.owner_name, s.title, s.visibility::text AS visibility,
       s.created_at, s.updated_at, s.archived_at
  FROM sessions.search_sessions s
 WHERE s.id = :id
   FOR UPDATE
"""

# Keyset pages in (updated_at DESC, id DESC) order. A NULL cursor selects the first page; rows
# inserted later sort before the cursor, so they never shift or duplicate later pages.
_SELECT_HISTORY_PAGE = """
SELECT s.id, s.owner_user_id, s.owner_name, s.title, s.visibility::text AS visibility,
       s.created_at, s.updated_at, s.archived_at,
       (SELECT count(*) FROM sessions.session_queries q WHERE q.session_id = s.id)::integer
           AS query_count
  FROM sessions.search_sessions s
 WHERE s.owner_user_id = :owner
   AND s.archived_at IS NULL
   AND (CAST(:after_ts AS timestamptz) IS NULL
        OR (s.updated_at, s.id) < (CAST(:after_ts AS timestamptz), CAST(:after_id AS uuid)))
 ORDER BY s.updated_at DESC, s.id DESC
 LIMIT :limit
"""

_SELECT_PUBLIC_PAGE = """
SELECT s.id, s.owner_user_id, s.owner_name, s.title, s.visibility::text AS visibility,
       s.created_at, s.updated_at, s.archived_at,
       (SELECT count(*) FROM sessions.session_queries q WHERE q.session_id = s.id)::integer
           AS query_count
  FROM sessions.search_sessions s
 WHERE s.visibility = 'public'
   AND s.archived_at IS NULL
   AND (CAST(:after_ts AS timestamptz) IS NULL
        OR (s.updated_at, s.id) < (CAST(:after_ts AS timestamptz), CAST(:after_id AS uuid)))
 ORDER BY s.updated_at DESC, s.id DESC
 LIMIT :limit
"""

_SELECT_SESSION_QUERIES = """
SELECT id, session_id, ord, query, mode, created_at, filters, result_doc_ids, agent_thread_id,
       answer_text, citation_doc_ids
  FROM sessions.session_queries
 WHERE session_id = :sid
 ORDER BY ord
"""

_SELECT_SESSION_FILES = """
SELECT id, session_id, doc_id, filename, uploaded_by, uploaded_at
  FROM sessions.session_files
 WHERE session_id = :sid
 ORDER BY uploaded_at, id
"""

# Read-only lookup in ingestion's `docs.documents` (DATA-MODEL §6), mirroring the retrieval ACL:
# visible iff it shares an access item with the viewer, or it is the viewer's own upload in this
# session. Unknown doc ids (e.g. deleted documents) are simply not returned: fail closed.
_SELECT_ACCESSIBLE_DOC_IDS = """
SELECT d.doc_id
  FROM docs.documents d
 WHERE d.doc_id = ANY(CAST(:doc_ids AS text[]))
   AND (d.access_item_ids && CAST(:access_item_ids AS text[])
        OR (d.owner_user_id::text = :viewer_id AND d.session_id::text = :session_id))
"""

_SELECT_POPULAR_FROM_VIEW = """
SELECT query, count, last_used
  FROM sessions.mv_popular_searches
 ORDER BY count DESC, last_used DESC, query
 LIMIT :limit
"""

# Same normalization and visibility rules as mv_popular_searches, for non-default windows.
_SELECT_POPULAR_LIVE = """
SELECT lower(btrim(regexp_replace(q.query, '\\s+', ' ', 'g'))) AS query,
       count(*)::integer                                       AS count,
       max(q.created_at)                                       AS last_used
  FROM sessions.session_queries q
  JOIN sessions.search_sessions s ON s.id = q.session_id
 WHERE s.visibility = 'public'
   AND s.archived_at IS NULL
   AND q.created_at >= now() - make_interval(days => :days)
 GROUP BY 1
 ORDER BY count DESC, last_used DESC, query
 LIMIT :limit
"""

_SELECT_QUERY = """
SELECT id, session_id, ord, query, mode, created_at, filters, result_doc_ids, agent_thread_id,
       answer_text, citation_doc_ids
  FROM sessions.session_queries
 WHERE id = :id
"""


def insert_session(
    conn: Connection,
    *,
    session_id: UUID,
    owner_user_id: UUID,
    owner_name: str,
    title: str | None,
    visibility: str,
    now: datetime,
) -> None:
    conn.execute(
        text(
            "INSERT INTO sessions.search_sessions "
            "(id, owner_user_id, owner_name, title, visibility, created_at, updated_at) "
            "VALUES (:id, :owner, :owner_name, :title, CAST(:visibility AS sessions.visibility), "
            ":now, :now)"
        ),
        {
            "id": session_id,
            "owner": owner_user_id,
            "owner_name": owner_name,
            "title": title,
            "visibility": visibility,
            "now": now,
        },
    )


def get_session(
    conn: Connection, session_id: UUID, *, for_update: bool = False
) -> SessionRow | None:
    statement = _SELECT_SESSION_FOR_UPDATE if for_update else _SELECT_SESSION
    row = conn.execute(text(statement), {"id": session_id}).mappings().one_or_none()
    return None if row is None else SessionRow(**row)


def update_title(conn: Connection, session_id: UUID, *, title: str, now: datetime) -> None:
    conn.execute(
        text(
            "UPDATE sessions.search_sessions SET title = :title, updated_at = :now WHERE id = :id"
        ),
        {"id": session_id, "title": title, "now": now},
    )


def update_visibility(
    conn: Connection, session_id: UUID, *, visibility: str, now: datetime
) -> None:
    conn.execute(
        text(
            "UPDATE sessions.search_sessions "
            "SET visibility = CAST(:visibility AS sessions.visibility), updated_at = :now "
            "WHERE id = :id"
        ),
        {"id": session_id, "visibility": visibility, "now": now},
    )


def mark_archived(conn: Connection, session_id: UUID, *, now: datetime) -> None:
    conn.execute(
        text(
            "UPDATE sessions.search_sessions "
            "SET archived_at = COALESCE(archived_at, :now), updated_at = :now WHERE id = :id"
        ),
        {"id": session_id, "now": now},
    )


def touch(conn: Connection, session_id: UUID, *, now: datetime, title_if_unset: str | None) -> None:
    """Bump updated_at; set the derived title only when the user has not chosen one."""
    conn.execute(
        text(
            "UPDATE sessions.search_sessions "
            "SET updated_at = :now, title = COALESCE(title, :title) WHERE id = :id"
        ),
        {"id": session_id, "now": now, "title": title_if_unset},
    )


def insert_query(
    conn: Connection,
    *,
    query_id: UUID,
    session_id: UUID,
    query: str,
    mode: str,
    filters: dict[str, object],
    result_doc_ids: list[str],
    now: datetime,
) -> int:
    """Append a query at the next `ord` (caller holds the session row lock). Returns the ord."""
    ord_value = conn.execute(
        text(
            "INSERT INTO sessions.session_queries "
            "(id, session_id, ord, query, mode, filters, result_doc_ids, created_at) "
            "SELECT :id, :sid, COALESCE(MAX(ord), 0) + 1, :query, :mode, "
            "CAST(:filters AS jsonb), CAST(:result_doc_ids AS text[]), :now "
            "FROM sessions.session_queries WHERE session_id = :sid "
            "RETURNING ord"
        ),
        {
            "id": query_id,
            "sid": session_id,
            "query": query,
            "mode": mode,
            "filters": json.dumps(filters),
            "result_doc_ids": result_doc_ids,
            "now": now,
        },
    ).scalar_one()
    return int(ord_value)


def get_query(conn: Connection, query_id: UUID) -> QueryRow | None:
    row = conn.execute(text(_SELECT_QUERY), {"id": query_id}).mappings().one_or_none()
    return None if row is None else QueryRow(**row)


def update_answer(
    conn: Connection,
    query_id: UUID,
    *,
    agent_thread_id: str,
    answer_text: str | None,
    citation_doc_ids: list[str],
) -> None:
    conn.execute(
        text(
            "UPDATE sessions.session_queries "
            "SET agent_thread_id = :thread, answer_text = :answer, "
            "citation_doc_ids = CAST(:citations AS text[]) WHERE id = :id"
        ),
        {
            "id": query_id,
            "thread": agent_thread_id,
            "answer": answer_text,
            "citations": citation_doc_ids,
        },
    )


def _page(
    conn: Connection, statement: str, params: dict[str, object], after: tuple[datetime, UUID] | None
) -> list[SessionRow]:
    after_ts, after_id = after if after is not None else (None, None)
    rows = conn.execute(
        text(statement), {**params, "after_ts": after_ts, "after_id": after_id}
    ).mappings()
    return [SessionRow(**row) for row in rows]


def history_page(
    conn: Connection, owner_user_id: UUID, *, after: tuple[datetime, UUID] | None, limit: int
) -> list[SessionRow]:
    return _page(conn, _SELECT_HISTORY_PAGE, {"owner": owner_user_id, "limit": limit}, after)


def public_page(
    conn: Connection, *, after: tuple[datetime, UUID] | None, limit: int
) -> list[SessionRow]:
    return _page(conn, _SELECT_PUBLIC_PAGE, {"limit": limit}, after)


def session_queries(conn: Connection, session_id: UUID) -> list[QueryRow]:
    rows = conn.execute(text(_SELECT_SESSION_QUERIES), {"sid": session_id}).mappings()
    return [QueryRow(**row) for row in rows]


def session_files(conn: Connection, session_id: UUID) -> list[FileRow]:
    rows = conn.execute(text(_SELECT_SESSION_FILES), {"sid": session_id}).mappings()
    return [FileRow(**row) for row in rows]


def accessible_doc_ids(
    conn: Connection,
    doc_ids: set[str],
    *,
    access_item_ids: frozenset[str],
    viewer_id: UUID,
    session_id: UUID,
) -> set[str]:
    if not doc_ids:
        return set()
    rows = conn.execute(
        text(_SELECT_ACCESSIBLE_DOC_IDS),
        {
            "doc_ids": sorted(doc_ids),
            "access_item_ids": sorted(access_item_ids),
            "viewer_id": str(viewer_id),
            "session_id": str(session_id),
        },
    ).scalars()
    return {str(doc_id) for doc_id in rows}


# --- popular searches ----------------------------------------------------------------------


def refresh_popular_searches(conn: Connection) -> None:
    conn.execute(text("SELECT sessions.refresh_popular_searches()"))


def refresh_popular_searches_if_stale(conn: Connection, *, max_age: timedelta) -> bool:
    refreshed = conn.execute(
        text("SELECT sessions.refresh_popular_searches_if_stale(:max_age)"), {"max_age": max_age}
    ).scalar_one()
    return bool(refreshed)


def popular_from_view(conn: Connection, *, limit: int) -> list[PopularRow]:
    rows = conn.execute(text(_SELECT_POPULAR_FROM_VIEW), {"limit": limit}).mappings()
    return [PopularRow(**row) for row in rows]


def popular_live(conn: Connection, *, window_days: int, limit: int) -> list[PopularRow]:
    rows = conn.execute(
        text(_SELECT_POPULAR_LIVE), {"days": window_days, "limit": limit}
    ).mappings()
    return [PopularRow(**row) for row in rows]


# --- session files -------------------------------------------------------------------------


def count_session_files(conn: Connection, session_id: UUID) -> int:
    count = conn.execute(
        text("SELECT count(*) FROM sessions.session_files WHERE session_id = :sid"),
        {"sid": session_id},
    ).scalar_one()
    return int(count)


def doc_id_taken(conn: Connection, doc_id: str) -> bool:
    """Read-only check in ingestion's docs.documents, so generated upload ids never collide."""
    found = conn.execute(
        text("SELECT 1 FROM docs.documents WHERE doc_id = :doc_id"), {"doc_id": doc_id}
    ).first()
    return found is not None


def insert_file(
    conn: Connection,
    *,
    file_id: UUID,
    session_id: UUID,
    doc_id: str,
    filename: str,
    uploaded_by: UUID,
    now: datetime,
) -> FileRow:
    row = (
        conn.execute(
            text(
                "INSERT INTO sessions.session_files "
                "(id, session_id, doc_id, filename, uploaded_by, uploaded_at) "
                "VALUES (:id, :sid, :doc_id, :filename, :uploaded_by, :now) "
                "ON CONFLICT (session_id, doc_id) DO UPDATE "
                "SET filename = EXCLUDED.filename, uploaded_at = EXCLUDED.uploaded_at "
                "RETURNING id, session_id, doc_id, filename, uploaded_by, uploaded_at"
            ),
            {
                "id": file_id,
                "sid": session_id,
                "doc_id": doc_id,
                "filename": filename,
                "uploaded_by": uploaded_by,
                "now": now,
            },
        )
        .mappings()
        .one()
    )
    return FileRow(**row)
