from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest

from knowledge_assistant.sessions import InvalidCursor, SessionNotFound
from knowledge_assistant.sessions.records import FileRow, QueryRow, SessionRow
from knowledge_assistant.sessions.rules import (
    MAX_PAGE_SIZE,
    UNTITLED,
    answer_visible,
    clamp_limit,
    decode_cursor,
    encode_cursor,
    page_of,
    query_view,
    redact_filters,
    referenced_doc_ids,
    session_view,
)

T0 = datetime(2026, 12, 1, 9, 0, 0, 123456, tzinfo=UTC)
ALICE = UUID("00000000-0000-0000-0000-00000000000a")
BOB = UUID("00000000-0000-0000-0000-00000000000b")
SESSION_ID = UUID("10000000-0000-0000-0000-000000000001")


def _session(
    *, visibility: str = "public", archived: bool = False, title: str | None = "Renewals"
) -> SessionRow:
    return SessionRow(
        id=SESSION_ID,
        owner_user_id=ALICE,
        owner_name="Alice",
        title=title,
        visibility=visibility,
        created_at=T0,
        updated_at=T0,
        archived_at=T0 if archived else None,
        query_count=1,
    )


def _query(
    *,
    results: list[str] | None = None,
    citations: list[str] | None = None,
    answer: str | None = "Voltix renews on 1 March [1].",
    filters: dict[str, object] | None = None,
) -> QueryRow:
    return QueryRow(
        id=uuid4(),
        session_id=SESSION_ID,
        ord=1,
        query="When does the Voltix contract renew?",
        mode="hybrid",
        created_at=T0,
        filters=filters or {},
        result_doc_ids=results if results is not None else ["PUB-DOC-001", "SEC-DOC-001"],
        agent_thread_id="thread-1",
        answer_text=answer,
        citation_doc_ids=citations if citations is not None else ["SEC-DOC-001"],
    )


def _file() -> FileRow:
    return FileRow(
        id=uuid4(),
        session_id=SESSION_ID,
        doc_id="UPL-AAA-001",
        filename="notes.md",
        uploaded_by=ALICE,
        uploaded_at=T0,
    )


# --- cursors and pages -----------------------------------------------------------------------


def test_cursor_round_trips_with_microseconds() -> None:
    cursor = encode_cursor(T0, SESSION_ID)

    assert decode_cursor(cursor) == (T0, SESSION_ID)
    assert "=" not in cursor


@pytest.mark.parametrize("cursor", ["", "not-base64!", "e30", "eyJ0IjogIngiLCAiaWQiOiAieSJ9"])
def test_tampered_cursor_is_rejected(cursor: str) -> None:
    with pytest.raises(InvalidCursor):
        decode_cursor(cursor)


def test_naive_timestamp_cursor_is_rejected() -> None:
    cursor = encode_cursor(T0.replace(tzinfo=None), SESSION_ID)

    with pytest.raises(InvalidCursor):
        decode_cursor(cursor)


def test_clamp_limit() -> None:
    assert clamp_limit(5) == 5
    assert clamp_limit(10_000) == MAX_PAGE_SIZE
    with pytest.raises(ValueError, match="limit"):
        clamp_limit(0)


def _rows(n: int) -> list[SessionRow]:
    return [
        SessionRow(
            id=uuid4(),
            owner_user_id=ALICE,
            owner_name="Alice",
            title=None,
            visibility="private",
            created_at=T0,
            updated_at=T0 - timedelta(minutes=i),
            archived_at=None,
        )
        for i in range(n)
    ]


def test_page_of_returns_cursor_of_last_item_when_more_rows_exist() -> None:
    rows = _rows(3)

    items, cursor = page_of(rows, 2)

    assert [item.session_id for item in items] == [rows[0].id, rows[1].id]
    assert cursor is not None
    assert decode_cursor(cursor) == (rows[1].updated_at, rows[1].id)
    assert items[0].title == UNTITLED


def test_page_of_last_page_has_no_cursor() -> None:
    items, cursor = page_of(_rows(2), 2)

    assert len(items) == 2
    assert cursor is None


# --- the public-session ACL rule (pure part of the leak test) ---------------------------------


def test_referenced_doc_ids_include_results_citations_and_filter_doc_ids() -> None:
    query = _query(
        filters={"doc_ids": ["F-1"], "related": {"doc_id": "F-2", "hops": 1}},
    )

    assert referenced_doc_ids([query]) == {"PUB-DOC-001", "SEC-DOC-001", "F-1", "F-2"}


def test_restricted_viewer_sees_query_but_not_answer_or_restricted_doc() -> None:
    view = query_view(_query(), {"PUB-DOC-001"}, is_owner=False)

    assert view.query == "When does the Voltix contract renew?"
    assert view.result_doc_ids == ["PUB-DOC-001"]
    assert view.answer_text is None
    assert view.answer_hidden is True
    assert view.agent_thread_id is None
    assert "SEC-DOC-001" not in view.model_dump_json()


def test_viewer_with_access_to_every_citation_sees_the_answer() -> None:
    view = query_view(_query(), {"PUB-DOC-001", "SEC-DOC-001"}, is_owner=False)

    assert view.answer_text == "Voltix renews on 1 March [1]."
    assert view.answer_hidden is False


def test_answer_is_hidden_if_any_single_citation_is_inaccessible() -> None:
    query = _query(citations=["PUB-DOC-001", "SEC-DOC-001"])

    assert not answer_visible(query, {"PUB-DOC-001"}, is_owner=False)
    assert not answer_visible(query, {"PUB-DOC-001"}, is_owner=True)


def test_uncited_answer_is_hidden_from_non_owners_only() -> None:
    query = _query(citations=[])

    assert not answer_visible(query, set(), is_owner=False)
    assert answer_visible(query, set(), is_owner=True)


def test_query_without_answer_is_not_marked_hidden() -> None:
    view = query_view(_query(answer=None), set(), is_owner=False)

    assert view.answer_text is None
    assert view.answer_hidden is False


def test_redact_filters_drops_inaccessible_doc_ids() -> None:
    filters: dict[str, object] = {
        "doc_ids": ["PUB-DOC-001", "SEC-DOC-001"],
        "related": {"doc_id": "SEC-DOC-001", "hops": 2},
        "scope": "team",
    }

    redacted = redact_filters(filters, {"PUB-DOC-001"})

    assert redacted == {"doc_ids": ["PUB-DOC-001"], "scope": "team"}
    assert filters["doc_ids"] == ["PUB-DOC-001", "SEC-DOC-001"]  # input untouched


def test_redact_filters_keeps_accessible_related_doc() -> None:
    filters: dict[str, object] = {"related": {"doc_id": "PUB-DOC-001"}}

    assert redact_filters(filters, {"PUB-DOC-001"}) == filters


def test_session_view_for_non_owner_hides_files_and_marks_not_owner() -> None:
    view = session_view(_session(), [_query()], [_file()], {"PUB-DOC-001"}, viewer_id=BOB)

    assert view.is_owner is False
    assert view.files == []
    assert view.queries[0].answer_hidden is True


def test_session_view_for_owner_shows_files_and_thread() -> None:
    accessible = {"PUB-DOC-001", "SEC-DOC-001"}

    view = session_view(_session(), [_query()], [_file()], accessible, viewer_id=ALICE)

    assert view.is_owner is True
    assert [f.doc_id for f in view.files] == ["UPL-AAA-001"]
    assert view.queries[0].agent_thread_id == "thread-1"
    assert view.queries[0].answer_text is not None


def test_private_session_of_another_user_is_not_found() -> None:
    with pytest.raises(SessionNotFound):
        session_view(_session(visibility="private"), [], [], set(), viewer_id=BOB)


def test_archived_public_session_is_not_found_for_others() -> None:
    with pytest.raises(SessionNotFound):
        session_view(_session(archived=True), [], [], set(), viewer_id=BOB)
