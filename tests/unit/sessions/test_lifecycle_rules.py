from datetime import UTC, date, datetime
from uuid import UUID, uuid4

import pytest

from knowledge_assistant.agent_workflow import Citation, RunView
from knowledge_assistant.retrieval import (
    Category,
    DateFilter,
    DocumentHit,
    DocumentResults,
    Format,
    RelatedFilter,
    SearchFilters,
    SearchRequest,
    SubType,
)
from knowledge_assistant.sessions import NotSessionOwner, SessionNotFound
from knowledge_assistant.sessions.records import SessionRow
from knowledge_assistant.sessions.rules import (
    TITLE_HARD_LIMIT,
    UNTITLED,
    can_view,
    check_visibility,
    citation_doc_ids,
    clean_title,
    derive_title,
    ensure_owner,
    filters_to_json,
    normalize_query,
    result_doc_ids,
)

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
OWNER = UUID("00000000-0000-0000-0000-00000000000a")
OTHER = UUID("00000000-0000-0000-0000-00000000000b")


def _session(*, visibility: str = "private", archived: bool = False) -> SessionRow:
    return SessionRow(
        id=uuid4(),
        owner_user_id=OWNER,
        owner_name="Alice",
        title=None,
        visibility=visibility,
        created_at=T0,
        updated_at=T0,
        archived_at=T0 if archived else None,
    )


def _hit(doc_id: str) -> DocumentHit:
    return DocumentHit(
        doc_id=doc_id,
        title=doc_id,
        sub_type=SubType.CONTRACT,
        category=Category.ENTERPRISE,
        source_system="sharepoint",
        source_url=f"https://example.invalid/{doc_id}",
        format=Format.PDF,
        event_at=T0,
        container="legal",
        score=1.0,
    )


def _run(*doc_ids: str, answer: str | None = "The answer [1].") -> RunView:
    return RunView(
        thread_id="thread-1",
        state="completed",
        hitl_mode="auto",
        query="q",
        answer=answer,
        citations=[
            Citation(n=n, doc_id=doc_id, chunk_id=f"{doc_id}#0", title=doc_id, quote="...")
            for n, doc_id in enumerate(doc_ids, start=1)
        ],
    )


# --- titles ----------------------------------------------------------------------------------


def test_derive_title_collapses_whitespace() -> None:
    assert derive_title("  Voltix   renewal\tnotice  ") == "Voltix renewal notice"


def test_derive_title_cuts_long_queries_at_a_word_boundary() -> None:
    query = "word " * 40

    title = derive_title(query, max_chars=20)

    assert title == "word word word word…"
    assert len(title) <= 20


def test_derive_title_of_blank_query_is_untitled() -> None:
    assert derive_title("   ") == UNTITLED


def test_clean_title_rejects_empty_and_too_long() -> None:
    with pytest.raises(ValueError, match="empty"):
        clean_title("   ")
    with pytest.raises(ValueError, match="at most"):
        clean_title("x" * (TITLE_HARD_LIMIT + 1))
    assert clean_title("  My   session ") == "My session"


def test_normalize_query_lowercases_and_collapses_whitespace() -> None:
    assert normalize_query("  Contract \t RENEWALS\n") == "contract renewals"


# --- visibility and ownership ----------------------------------------------------------------


def test_check_visibility_accepts_only_known_values() -> None:
    assert check_visibility("public") == "public"
    assert check_visibility("private") == "private"
    with pytest.raises(ValueError, match="visibility"):
        check_visibility("friends")


def test_owner_can_view_own_private_and_archived_sessions() -> None:
    assert can_view(_session(), OWNER)
    assert can_view(_session(archived=True), OWNER)


def test_others_see_only_public_unarchived_sessions() -> None:
    assert not can_view(_session(), OTHER)
    assert can_view(_session(visibility="public"), OTHER)
    assert not can_view(_session(visibility="public", archived=True), OTHER)


def test_ensure_owner_returns_row_for_owner() -> None:
    row = _session()

    assert ensure_owner(row, OWNER) is row


def test_ensure_owner_hides_private_sessions_of_others_as_not_found() -> None:
    with pytest.raises(SessionNotFound):
        ensure_owner(_session(), OTHER)
    with pytest.raises(SessionNotFound):
        ensure_owner(None, OWNER)


def test_ensure_owner_rejects_non_owner_of_public_session() -> None:
    with pytest.raises(NotSessionOwner):
        ensure_owner(_session(visibility="public"), OTHER)


# --- what record_search / record_answer store --------------------------------------------------


def test_filters_to_json_omits_defaults_and_round_trips() -> None:
    filters = SearchFilters(
        dates=[DateFilter(from_=date(2026, 1, 1))],
        related=RelatedFilter(doc_id="ENT-CON-003"),
        doc_ids=["ENT-CON-003"],
    )
    request = SearchRequest(query="renewal", mode="fts", filters=filters)

    stored = filters_to_json(request)

    assert stored["doc_ids"] == ["ENT-CON-003"]
    assert "scope" not in stored  # default omitted
    assert SearchFilters.model_validate(stored) == filters


def test_result_doc_ids_keep_rank_order_without_duplicates() -> None:
    results = DocumentResults(
        hits=[_hit("B"), _hit("A"), _hit("B")], total_candidates=3, latency_ms=1.0
    )

    assert result_doc_ids(results) == ["B", "A"]


def test_citation_doc_ids_are_unique_in_citation_order() -> None:
    assert citation_doc_ids(_run("D2", "D1", "D2")) == ["D2", "D1"]
    assert citation_doc_ids(_run()) == []
