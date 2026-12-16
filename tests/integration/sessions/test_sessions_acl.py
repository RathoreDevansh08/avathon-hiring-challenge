"""Security invariants of public sessions (SPEC-sessions success criteria)."""

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from knowledge_assistant.agent_workflow import Citation, RunView
from knowledge_assistant.identity import AccessContext
from knowledge_assistant.retrieval import (
    Category,
    DocumentHit,
    DocumentResults,
    Format,
    RelatedFilter,
    SearchFilters,
    SearchRequest,
    SubType,
)
from knowledge_assistant.sessions import NotSessionOwner, SessionNotFound
from knowledge_assistant.sessions.service import SessionService

pytestmark = pytest.mark.integration

PUBLIC_DOC = "TST-SES-001"  # access item "general": everyone in these tests
RESTRICTED_DOC = "TST-SES-002"  # access item "legal-restricted": only Alice and Carol

CtxFactory = Callable[[str, set[str]], AccessContext]


def _hit(doc_id: str) -> DocumentHit:
    return DocumentHit(
        doc_id=doc_id,
        title=doc_id,
        sub_type=SubType.CONTRACT,
        category=Category.ENTERPRISE,
        source_system="sharepoint",
        source_url=f"https://example.invalid/{doc_id}",
        format=Format.PDF,
        event_at=datetime(2026, 1, 1, tzinfo=UTC),
        container="legal",
        score=1.0,
    )


def _results(*doc_ids: str) -> DocumentResults:
    return DocumentResults(
        hits=[_hit(d) for d in doc_ids], total_candidates=len(doc_ids), latency_ms=1.0
    )


def _run(thread_id: str, answer: str, *cited: str) -> RunView:
    return RunView(
        thread_id=thread_id,
        state="completed",
        hitl_mode="auto",
        query="q",
        answer=answer,
        citations=[
            Citation(n=n, doc_id=d, chunk_id=f"{d}#0", title=d, quote="...")
            for n, d in enumerate(cited, start=1)
        ],
    )


@pytest.fixture
def docs(seed_doc: Callable[..., None]) -> None:
    seed_doc(PUBLIC_DOC, access_item_ids=["general"])
    seed_doc(RESTRICTED_DOC, access_item_ids=["legal-restricted"])


@pytest.fixture
def alice(ctx_factory: CtxFactory) -> AccessContext:
    return ctx_factory("alice.full", {"general", "legal-restricted"})


@pytest.fixture
def bob(ctx_factory: CtxFactory) -> AccessContext:
    return ctx_factory("bob.restricted", {"general"})


@pytest.fixture
def carol(ctx_factory: CtxFactory) -> AccessContext:
    return ctx_factory("carol.legal", {"general", "legal-restricted"})


def _public_session_citing_restricted_doc(service: SessionService, alice: AccessContext) -> UUID:
    session_id = service.create_session(alice, visibility="public")
    request = SearchRequest(
        query="When does the Voltix contract renew?",
        mode="hybrid",
        filters=SearchFilters(
            doc_ids=[PUBLIC_DOC, RESTRICTED_DOC],
            related=RelatedFilter(doc_id=RESTRICTED_DOC),
        ),
    )
    query_id = service.record_search(
        session_id, alice, request, _results(PUBLIC_DOC, RESTRICTED_DOC)
    )
    service.record_answer(
        query_id,
        alice,
        _run(str(query_id), "Voltix renews on 1 March [1][2].", PUBLIC_DOC, RESTRICTED_DOC),
    )
    return session_id


@pytest.mark.usefixtures("docs")
def test_leak_restricted_viewer_sees_query_but_not_answer_or_restricted_doc_id(
    service: SessionService, alice: AccessContext, bob: AccessContext
) -> None:
    session_id = _public_session_citing_restricted_doc(service, alice)

    view = service.get_session(session_id, bob)

    assert view.is_owner is False
    [query] = view.queries
    assert query.query == "When does the Voltix contract renew?"
    assert query.result_doc_ids == [PUBLIC_DOC]
    assert query.answer_text is None
    assert query.answer_hidden is True
    assert query.agent_thread_id is None
    assert query.filters.get("doc_ids") == [PUBLIC_DOC]
    assert "related" not in query.filters
    assert RESTRICTED_DOC not in view.model_dump_json()


@pytest.mark.usefixtures("docs")
def test_viewer_with_access_to_every_cited_doc_sees_the_answer(
    service: SessionService, alice: AccessContext, carol: AccessContext
) -> None:
    session_id = _public_session_citing_restricted_doc(service, alice)

    [query] = service.get_session(session_id, carol).queries

    assert query.answer_text == "Voltix renews on 1 March [1][2]."
    assert query.answer_hidden is False
    assert query.result_doc_ids == [PUBLIC_DOC, RESTRICTED_DOC]


@pytest.mark.usefixtures("docs")
def test_answer_citing_only_accessible_docs_is_shown_to_restricted_viewer(
    service: SessionService, alice: AccessContext, bob: AccessContext
) -> None:
    session_id = service.create_session(alice, visibility="public")
    query_id = service.record_search(
        session_id, alice, SearchRequest(query="ops handbook"), _results(PUBLIC_DOC)
    )
    service.record_answer(query_id, alice, _run(str(query_id), "See the handbook [1].", PUBLIC_DOC))

    [query] = service.get_session(session_id, bob).queries

    assert query.answer_text == "See the handbook [1]."
    assert query.answer_hidden is False


@pytest.mark.usefixtures("docs")
def test_owner_sees_own_session_in_full(service: SessionService, alice: AccessContext) -> None:
    session_id = _public_session_citing_restricted_doc(service, alice)

    view = service.get_session(session_id, alice)

    assert view.is_owner is True
    [query] = view.queries
    assert query.answer_text is not None
    assert query.agent_thread_id is not None
    assert query.result_doc_ids == [PUBLIC_DOC, RESTRICTED_DOC]


@pytest.mark.usefixtures("docs")
def test_private_session_of_another_user_is_not_found(
    service: SessionService, alice: AccessContext, bob: AccessContext
) -> None:
    session_id = service.create_session(alice, visibility="private")
    service.record_search(session_id, alice, SearchRequest(query="secret"), _results(PUBLIC_DOC))

    with pytest.raises(SessionNotFound):
        service.get_session(session_id, bob)


def test_unknown_session_is_not_found(service: SessionService, alice: AccessContext) -> None:
    with pytest.raises(SessionNotFound):
        service.get_session(uuid4(), alice)


def test_making_a_session_private_hides_it_again(
    service: SessionService, alice: AccessContext, bob: AccessContext
) -> None:
    session_id = service.create_session(alice, visibility="public")
    service.get_session(session_id, bob)

    service.set_visibility(session_id, alice, "private")

    with pytest.raises(SessionNotFound):
        service.get_session(session_id, bob)


def test_archived_public_session_is_not_found_for_others(
    service: SessionService, alice: AccessContext, bob: AccessContext
) -> None:
    session_id = service.create_session(alice, visibility="public")

    service.archive(session_id, alice)

    with pytest.raises(SessionNotFound):
        service.get_session(session_id, bob)
    assert service.get_session(session_id, alice).is_owner


@pytest.mark.usefixtures("docs")
def test_only_the_owner_may_change_a_session(
    service: SessionService, alice: AccessContext, bob: AccessContext
) -> None:
    public_id = service.create_session(alice, visibility="public")
    private_id = service.create_session(alice, visibility="private")
    query_id = service.record_search(
        public_id, alice, SearchRequest(query="renewal"), _results(PUBLIC_DOC)
    )

    with pytest.raises(NotSessionOwner):
        service.rename(public_id, bob, "hijacked")
    with pytest.raises(NotSessionOwner):
        service.set_visibility(public_id, bob, "private")
    with pytest.raises(NotSessionOwner):
        service.archive(public_id, bob)
    with pytest.raises(NotSessionOwner):
        service.record_search(public_id, bob, SearchRequest(query="x"), _results())
    with pytest.raises(NotSessionOwner):
        service.record_answer(query_id, bob, _run("t", "forged", PUBLIC_DOC))
    # A private session of someone else does not even exist for the caller.
    with pytest.raises(SessionNotFound):
        service.rename(private_id, bob, "hijacked")

    assert service.get_session(public_id, alice).summary.title == "renewal"


@pytest.mark.usefixtures("docs")
def test_session_upload_is_visible_only_to_its_owner(
    service: SessionService,
    alice: AccessContext,
    bob: AccessContext,
    tmp_path: Path,
) -> None:
    upload = tmp_path / "notes.md"
    upload.write_text("# Notes\nVoltix renewal checklist.\n", encoding="utf-8")
    session_id = service.create_session(alice, visibility="public")

    file_view = service.add_session_file(session_id, alice, path=upload, filename="notes.md")
    query_id = service.record_search(
        session_id, alice, SearchRequest(query="checklist"), _results(file_view.doc_id, PUBLIC_DOC)
    )
    service.record_answer(query_id, alice, _run(str(query_id), "Checklist [1].", file_view.doc_id))

    owner_view = service.get_session(session_id, alice)
    other_view = service.get_session(session_id, bob)

    assert [f.doc_id for f in owner_view.files] == [file_view.doc_id]
    assert owner_view.queries[0].answer_text == "Checklist [1]."
    assert other_view.files == []
    assert other_view.queries[0].result_doc_ids == [PUBLIC_DOC]
    assert other_view.queries[0].answer_hidden is True
    assert file_view.doc_id not in other_view.model_dump_json()
