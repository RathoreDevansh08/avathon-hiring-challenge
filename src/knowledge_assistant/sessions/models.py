"""Pydantic models and exceptions crossing the sessions module boundary."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

Visibility = Literal["private", "public"]

# Shown by the UI in place of an answer the viewer may not see (SPEC-sessions, get_session).
HIDDEN_ANSWER_NOTICE = "Re-run to see results from documents you can access"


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


class InvalidCursor(ValueError):
    """A pagination cursor that this module did not issue (or that was tampered with)."""


class InvalidUpload(ValueError):
    """An uploaded file that cannot be added to a session (format or size)."""
