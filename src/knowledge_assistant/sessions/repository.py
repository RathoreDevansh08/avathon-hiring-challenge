"""SQL for the `sessions` schema. The only module code that touches the database.

All statements use bound parameters; functions take an open Connection so the service controls
transactions.
"""

import json
from datetime import datetime
from uuid import UUID

from sqlalchemy import Connection, text

from knowledge_assistant.sessions.records import QueryRow, SessionRow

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


def touch(conn: Connection, session_id: UUID, *, now: datetime, title_if_unset: str) -> None:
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
