"""Public API of the sessions module (spec/SPEC-sessions.md).

Public visibility never weakens the ACL: views are filtered by the viewer's AccessContext.
Functions delegate to a process-wide `SessionService` on `platform.get_engine()`; tests build
their own `SessionService` with an injected engine and clock.
"""

from functools import lru_cache
from pathlib import Path
from uuid import UUID

from knowledge_assistant.agent_workflow import RunView
from knowledge_assistant.identity import AccessContext
from knowledge_assistant.platform import get_engine
from knowledge_assistant.retrieval import DocumentResults, SearchRequest
from knowledge_assistant.sessions.models import (
    HIDDEN_ANSWER_NOTICE,
    InvalidCursor,
    InvalidUpload,
    NotSessionOwner,
    Page,
    PopularSearch,
    SessionFileView,
    SessionNotFound,
    SessionQueryView,
    SessionSummary,
    SessionView,
    Visibility,
)
from knowledge_assistant.sessions.service import SessionService

__all__ = [
    "HIDDEN_ANSWER_NOTICE",
    "InvalidCursor",
    "InvalidUpload",
    "NotSessionOwner",
    "Page",
    "PopularSearch",
    "SessionFileView",
    "SessionNotFound",
    "SessionQueryView",
    "SessionSummary",
    "SessionView",
    "Visibility",
    "add_session_file",
    "archive",
    "create_session",
    "get_session",
    "list_history",
    "list_public",
    "popular_searches",
    "record_answer",
    "record_search",
    "refresh_popular_searches",
    "rename",
    "set_visibility",
]


@lru_cache(maxsize=1)
def _service() -> SessionService:
    return SessionService(get_engine())


def create_session(ctx: AccessContext, *, visibility: Visibility, title: str | None = None) -> UUID:
    return _service().create_session(ctx, visibility=visibility, title=title)


def rename(session_id: UUID, ctx: AccessContext, title: str) -> None:
    _service().rename(session_id, ctx, title)


def set_visibility(session_id: UUID, ctx: AccessContext, visibility: Visibility) -> None:
    _service().set_visibility(session_id, ctx, visibility)


def archive(session_id: UUID, ctx: AccessContext) -> None:
    _service().archive(session_id, ctx)


def record_search(
    session_id: UUID, ctx: AccessContext, request: SearchRequest, results: DocumentResults
) -> UUID:
    """Append a query to the session. Returns the session query id."""
    return _service().record_search(session_id, ctx, request, results)


def record_answer(session_query_id: UUID, ctx: AccessContext, run: RunView) -> None:
    _service().record_answer(session_query_id, ctx, run)


def list_history(
    ctx: AccessContext, *, limit: int = 20, cursor: str | None = None
) -> Page[SessionSummary]:
    """The caller's own, non-archived sessions, newest activity first (keyset-paginated)."""
    return _service().list_history(ctx, limit=limit, cursor=cursor)


def list_public(
    ctx: AccessContext, *, limit: int = 20, cursor: str | None = None
) -> Page[SessionSummary]:
    """Public, non-archived sessions of everyone, newest activity first (keyset-paginated)."""
    return _service().list_public(ctx, limit=limit, cursor=cursor)


def get_session(session_id: UUID, ctx: AccessContext) -> SessionView:
    """The session as this viewer may see it; private sessions of others are SessionNotFound."""
    return _service().get_session(session_id, ctx)


def popular_searches(*, limit: int = 10, window_days: int = 30) -> list[PopularSearch]:
    """Popular public query text with counts (no results). Refreshes the view if > 10 min old."""
    return _service().popular_searches(limit=limit, window_days=window_days)


def refresh_popular_searches() -> None:
    """Refresh the popular-searches view now (additive helper: on-demand refresh)."""
    _service().refresh_popular_searches()


def add_session_file(
    session_id: UUID, ctx: AccessContext, *, path: Path, filename: str
) -> SessionFileView:
    """Stretch: ingest an uploaded file into this session (via ingestion.ingest_upload)."""
    return _service().add_session_file(session_id, ctx, path=path, filename=filename)
