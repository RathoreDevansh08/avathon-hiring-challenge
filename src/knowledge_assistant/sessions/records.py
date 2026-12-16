"""Internal row records of the `sessions` schema (plain dataclasses, no I/O)."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from uuid import UUID


@dataclass(frozen=True, slots=True)
class SessionRow:
    id: UUID
    owner_user_id: UUID
    owner_name: str
    title: str | None
    visibility: str
    created_at: datetime
    updated_at: datetime
    archived_at: datetime | None
    query_count: int = 0


@dataclass(frozen=True, slots=True)
class QueryRow:
    id: UUID
    session_id: UUID
    ord: int
    query: str
    mode: str
    created_at: datetime
    filters: dict[str, Any] = field(default_factory=dict)
    result_doc_ids: list[str] = field(default_factory=list)
    agent_thread_id: str | None = None
    answer_text: str | None = None
    citation_doc_ids: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class PopularRow:
    query: str
    count: int
    last_used: datetime


@dataclass(frozen=True, slots=True)
class FileRow:
    id: UUID
    session_id: UUID
    doc_id: str
    filename: str
    uploaded_by: UUID
    uploaded_at: datetime
