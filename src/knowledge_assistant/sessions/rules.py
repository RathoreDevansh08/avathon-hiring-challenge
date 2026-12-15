"""Pure rules of the sessions module: no I/O, unit-testable without services."""

import base64
import binascii
import json
from collections.abc import Iterable, Sequence
from datetime import datetime
from uuid import UUID

from knowledge_assistant.agent_workflow import RunView
from knowledge_assistant.retrieval import DocumentResults, SearchRequest
from knowledge_assistant.sessions.models import (
    InvalidCursor,
    NotSessionOwner,
    SessionFileView,
    SessionNotFound,
    SessionQueryView,
    SessionSummary,
    SessionView,
    Visibility,
)
from knowledge_assistant.sessions.records import FileRow, QueryRow, SessionRow

TITLE_MAX_CHARS = 80
TITLE_HARD_LIMIT = 200  # mirrors the CHECK constraint in migration 0005
UNTITLED = "New session"
MAX_PAGE_SIZE = 100


def normalize_query(text: str) -> str:
    """Lowercase and collapse whitespace; matches the SQL of `mv_popular_searches`."""
    return " ".join(text.split()).lower()


def derive_title(query: str, *, max_chars: int = TITLE_MAX_CHARS) -> str:
    """Title from the first query: whitespace collapsed, cut at a word boundary with an ellipsis."""
    collapsed = " ".join(query.split())
    if not collapsed:
        return UNTITLED
    if len(collapsed) <= max_chars:
        return collapsed
    cut = collapsed[: max_chars - 1]
    ends_mid_word = collapsed[len(cut)] != " "
    if ends_mid_word and " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip() + "…"


def clean_title(title: str) -> str:
    """Validate a user-supplied title; raises ValueError when empty or too long."""
    collapsed = " ".join(title.split())
    if not collapsed:
        raise ValueError("title must not be empty")
    if len(collapsed) > TITLE_HARD_LIMIT:
        raise ValueError(f"title must be at most {TITLE_HARD_LIMIT} characters")
    return collapsed


def unique_in_order(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered


def filters_to_json(request: SearchRequest) -> dict[str, object]:
    """The request's filters as JSON (aliases, defaults omitted): round-trips via SearchFilters."""
    return request.filters.model_dump(mode="json", by_alias=True, exclude_defaults=True)


def result_doc_ids(results: DocumentResults) -> list[str]:
    return unique_in_order(hit.doc_id for hit in results.hits)


def citation_doc_ids(run: RunView) -> list[str]:
    return unique_in_order(citation.doc_id for citation in run.citations)


def check_visibility(visibility: str) -> Visibility:
    if visibility == "private":
        return "private"
    if visibility == "public":
        return "public"
    raise ValueError("visibility must be 'private' or 'public'")


def can_view(row: SessionRow, viewer_id: UUID) -> bool:
    """Owners see their sessions; others only public, non-archived ones."""
    if row.owner_user_id == viewer_id:
        return True
    return row.visibility == "public" and row.archived_at is None


def ensure_owner(row: SessionRow | None, viewer_id: UUID) -> SessionRow:
    """Gate every write. Sessions the viewer cannot even see are `SessionNotFound`."""
    if row is None or not can_view(row, viewer_id):
        raise SessionNotFound("session not found")
    if row.owner_user_id != viewer_id:
        raise NotSessionOwner("only the owner may change this session")
    return row


# --- keyset pagination ---------------------------------------------------------------------


def clamp_limit(limit: int) -> int:
    if limit < 1:
        raise ValueError("limit must be at least 1")
    return min(limit, MAX_PAGE_SIZE)


def encode_cursor(updated_at: datetime, session_id: UUID) -> str:
    """Opaque cursor = position of the last row of a page in (updated_at DESC, id DESC) order."""
    payload = json.dumps({"t": updated_at.isoformat(), "id": str(session_id)})
    return base64.urlsafe_b64encode(payload.encode()).decode().rstrip("=")


def decode_cursor(cursor: str) -> tuple[datetime, UUID]:
    try:
        padded = cursor + "=" * (-len(cursor) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode()))
        updated_at = datetime.fromisoformat(payload["t"])
        session_id = UUID(payload["id"])
    except (binascii.Error, ValueError, KeyError, TypeError, UnicodeDecodeError) as exc:
        raise InvalidCursor("invalid pagination cursor") from exc
    if updated_at.tzinfo is None:
        raise InvalidCursor("invalid pagination cursor")
    return updated_at, session_id


def session_summary(row: SessionRow) -> SessionSummary:
    return SessionSummary(
        session_id=row.id,
        owner_user_id=row.owner_user_id,
        owner_name=row.owner_name,
        title=row.title or UNTITLED,
        visibility=check_visibility(row.visibility),
        query_count=row.query_count,
        updated_at=row.updated_at,
    )


def page_of(rows: Sequence[SessionRow], limit: int) -> tuple[list[SessionSummary], str | None]:
    """`rows` were fetched with `limit + 1`; the extra row only signals that a next page exists."""
    items = [session_summary(row) for row in rows[:limit]]
    if len(rows) <= limit:
        return items, None
    last = rows[limit - 1]
    return items, encode_cursor(last.updated_at, last.id)


# --- the public-session ACL rule -------------------------------------------------------------


def _filter_doc_ids(filters: dict[str, object]) -> list[str]:
    ids: list[str] = []
    doc_ids = filters.get("doc_ids")
    if isinstance(doc_ids, list):
        ids.extend(str(doc_id) for doc_id in doc_ids)
    related = filters.get("related")
    if isinstance(related, dict) and "doc_id" in related:
        ids.append(str(related["doc_id"]))
    return ids


def referenced_doc_ids(queries: Iterable[QueryRow]) -> set[str]:
    """Every doc id a session view could reveal: results, citations, and doc ids in filters."""
    ids: set[str] = set()
    for query in queries:
        ids.update(query.result_doc_ids)
        ids.update(query.citation_doc_ids)
        ids.update(_filter_doc_ids(query.filters))
    return ids


def redact_filters(filters: dict[str, object], accessible: set[str]) -> dict[str, object]:
    """Drop doc ids the viewer cannot access from `doc_ids` and `related`."""
    redacted = dict(filters)
    doc_ids = redacted.get("doc_ids")
    if isinstance(doc_ids, list):
        redacted["doc_ids"] = [doc_id for doc_id in doc_ids if str(doc_id) in accessible]
    related = redacted.get("related")
    if isinstance(related, dict) and str(related.get("doc_id")) not in accessible:
        del redacted["related"]
    return redacted


def answer_visible(query: QueryRow, accessible: set[str], *, is_owner: bool) -> bool:
    """An answer is shown only if EVERY cited doc is accessible to the viewer.

    Non-owners additionally never see an answer without citations: nothing proves which
    documents it was built from, so it fails closed.
    """
    if query.answer_text is None:
        return False
    if not is_owner and not query.citation_doc_ids:
        return False
    return all(doc_id in accessible for doc_id in query.citation_doc_ids)


def query_view(query: QueryRow, accessible: set[str], *, is_owner: bool) -> SessionQueryView:
    visible = answer_visible(query, accessible, is_owner=is_owner)
    return SessionQueryView(
        query_id=query.id,
        ord=query.ord,
        query=query.query,
        mode=query.mode,
        filters=redact_filters(query.filters, accessible),
        result_doc_ids=[doc_id for doc_id in query.result_doc_ids if doc_id in accessible],
        agent_thread_id=query.agent_thread_id if is_owner else None,
        answer_text=query.answer_text if visible else None,
        answer_hidden=query.answer_text is not None and not visible,
        created_at=query.created_at,
    )


def session_view(
    session: SessionRow,
    queries: Sequence[QueryRow],
    files: Sequence[FileRow],
    accessible: set[str],
    *,
    viewer_id: UUID,
) -> SessionView:
    """Viewer-specific view. The ACL applies to every viewer, owners included (revoked access)."""
    if not can_view(session, viewer_id):
        raise SessionNotFound("session not found")
    is_owner = session.owner_user_id == viewer_id
    return SessionView(
        summary=session_summary(session),
        is_owner=is_owner,
        queries=[query_view(query, accessible, is_owner=is_owner) for query in queries],
        # Session uploads are visible only to their owner (SPEC-ingestion, upload path).
        files=[
            SessionFileView(doc_id=f.doc_id, filename=f.filename, uploaded_at=f.uploaded_at)
            for f in files
        ]
        if is_owner
        else [],
    )
