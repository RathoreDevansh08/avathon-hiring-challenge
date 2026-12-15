"""Public API of the sessions module (spec/SPEC-sessions.md). CONTRACT: stubs until implemented.

Public visibility never weakens the ACL: views are filtered by the viewer's AccessContext.
"""

from datetime import datetime
from pathlib import Path
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from knowledge_assistant.agent_workflow import RunView
from knowledge_assistant.identity import AccessContext
from knowledge_assistant.retrieval import DocumentResults, SearchRequest

Visibility = Literal["private", "public"]


class SessionSummary(BaseModel):
    session_id: UUID
    owner_user_id: UUID
    owner_name: str
    title: str
    visibility: Visibility
    query_count: int
    updated_at: datetime


class SessionQueryView(BaseModel):
    query_id: UUID
    ord: int
    query: str
    mode: str
    filters: dict[str, object] = Field(default_factory=dict)
    result_doc_ids: list[str] = Field(default_factory=list)  # filtered by the viewer's ACL
    agent_thread_id: str | None = None
    answer_text: str | None = None  # None when hidden from this viewer
    answer_hidden: bool = False
    created_at: datetime


class SessionFileView(BaseModel):
    doc_id: str
    filename: str
    uploaded_at: datetime


class SessionView(BaseModel):
    summary: SessionSummary
    is_owner: bool
    queries: list[SessionQueryView]
    files: list[SessionFileView] = Field(default_factory=list)


class PopularSearch(BaseModel):
    query: str
    count: int
    last_used: datetime


class Page[T](BaseModel):
    items: list[T]
    next_cursor: str | None = None


class SessionNotFound(Exception):
    """Unknown session, or a private session of another user (deliberately indistinguishable)."""


class NotSessionOwner(Exception):
    """Only the owner may change a session."""


def create_session(ctx: AccessContext, *, visibility: Visibility, title: str | None = None) -> UUID:
    raise NotImplementedError("contract stub: implemented by the sessions module")


def rename(session_id: UUID, ctx: AccessContext, title: str) -> None:
    raise NotImplementedError("contract stub: implemented by the sessions module")


def set_visibility(session_id: UUID, ctx: AccessContext, visibility: Visibility) -> None:
    raise NotImplementedError("contract stub: implemented by the sessions module")


def archive(session_id: UUID, ctx: AccessContext) -> None:
    raise NotImplementedError("contract stub: implemented by the sessions module")


def record_search(
    session_id: UUID, ctx: AccessContext, request: SearchRequest, results: DocumentResults
) -> UUID:
    """Append a query to the session. Returns the session query id."""
    raise NotImplementedError("contract stub: implemented by the sessions module")


def record_answer(session_query_id: UUID, ctx: AccessContext, run: RunView) -> None:
    raise NotImplementedError("contract stub: implemented by the sessions module")


def list_history(
    ctx: AccessContext, *, limit: int = 20, cursor: str | None = None
) -> Page[SessionSummary]:
    raise NotImplementedError("contract stub: implemented by the sessions module")


def list_public(
    ctx: AccessContext, *, limit: int = 20, cursor: str | None = None
) -> Page[SessionSummary]:
    raise NotImplementedError("contract stub: implemented by the sessions module")


def get_session(session_id: UUID, ctx: AccessContext) -> SessionView:
    raise NotImplementedError("contract stub: implemented by the sessions module")


def popular_searches(*, limit: int = 10, window_days: int = 30) -> list[PopularSearch]:
    raise NotImplementedError("contract stub: implemented by the sessions module")


def add_session_file(
    session_id: UUID, ctx: AccessContext, *, path: Path, filename: str
) -> SessionFileView:
    """Stretch: ingest an uploaded file into this session (via ingestion.ingest_upload)."""
    raise NotImplementedError("contract stub: implemented by the sessions module")
