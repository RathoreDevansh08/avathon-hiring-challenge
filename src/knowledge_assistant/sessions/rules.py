"""Pure rules of the sessions module: no I/O, unit-testable without services."""

from collections.abc import Iterable
from uuid import UUID

from knowledge_assistant.agent_workflow import RunView
from knowledge_assistant.retrieval import DocumentResults, SearchRequest
from knowledge_assistant.sessions.models import NotSessionOwner, SessionNotFound, Visibility
from knowledge_assistant.sessions.records import SessionRow

TITLE_MAX_CHARS = 80
TITLE_HARD_LIMIT = 200  # mirrors the CHECK constraint in migration 0005
UNTITLED = "New session"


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
