"""History / public feed pagination, recording and popular searches on real Postgres."""

from collections.abc import Callable
from uuid import UUID

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, text

from knowledge_assistant.identity import AccessContext
from knowledge_assistant.retrieval import DocumentResults, SearchFilters, SearchRequest
from knowledge_assistant.sessions import InvalidCursor, SessionSummary
from knowledge_assistant.sessions.service import SessionService

pytestmark = pytest.mark.integration

CtxFactory = Callable[[str, set[str]], AccessContext]
NO_RESULTS = DocumentResults(hits=[], total_candidates=0, latency_ms=1.0)


@pytest.fixture
def alice(ctx_factory: CtxFactory) -> AccessContext:
    return ctx_factory("alice.full", {"general"})


@pytest.fixture
def bob(ctx_factory: CtxFactory) -> AccessContext:
    return ctx_factory("bob.restricted", {"general"})


def _all_pages(
    fetch: Callable[[str | None], tuple[list[SessionSummary], str | None]],
    between_pages: Callable[[], None] = lambda: None,
) -> list[UUID]:
    seen: list[UUID] = []
    cursor: str | None = None
    while True:
        items, cursor = fetch(cursor)
        seen.extend(item.session_id for item in items)
        if cursor is None:
            return seen
        between_pages()


# --- recording -------------------------------------------------------------------------------


def test_title_is_derived_from_first_query_and_queries_are_ordered(
    service: SessionService, alice: AccessContext
) -> None:
    session_id = service.create_session(alice, visibility="private")
    filters = SearchFilters(doc_ids=["TST-SES-001"], scope="team")

    service.record_search(
        session_id,
        alice,
        SearchRequest(query="  Voltix   renewal ", mode="fts", filters=filters),
        NO_RESULTS,
    )
    service.record_search(session_id, alice, SearchRequest(query="second query"), NO_RESULTS)

    view = service.get_session(session_id, alice)
    assert view.summary.title == "Voltix renewal"
    assert view.summary.query_count == 2
    assert [q.ord for q in view.queries] == [1, 2]
    first = view.queries[0]
    assert first.mode == "fts"
    assert SearchFilters.model_validate(first.filters).scope == "team"


def test_explicit_title_is_kept_and_rename_changes_it(
    service: SessionService, alice: AccessContext
) -> None:
    session_id = service.create_session(alice, visibility="private", title="My research")
    service.record_search(session_id, alice, SearchRequest(query="ignored"), NO_RESULTS)
    assert service.get_session(session_id, alice).summary.title == "My research"

    service.rename(session_id, alice, "Renamed")

    assert service.get_session(session_id, alice).summary.title == "Renamed"


# --- pagination ------------------------------------------------------------------------------


def test_history_pagination_is_stable_while_new_sessions_are_inserted(
    service: SessionService, alice: AccessContext
) -> None:
    original = [service.create_session(alice, visibility="private") for _ in range(7)]
    inserted: list[UUID] = []

    def fetch(cursor: str | None) -> tuple[list[SessionSummary], str | None]:
        page = service.list_history(alice, limit=3, cursor=cursor)
        return page.items, page.next_cursor

    def insert_new() -> None:
        inserted.append(service.create_session(alice, visibility="private"))

    seen = _all_pages(fetch, between_pages=insert_new)

    assert seen == list(reversed(original))  # newest first, no duplicates, no gaps
    assert not set(inserted) & set(seen)
    first_page = service.list_history(alice, limit=3).items
    assert first_page[0].session_id == inserted[-1]


def test_history_lists_only_own_unarchived_sessions(
    service: SessionService, alice: AccessContext, bob: AccessContext
) -> None:
    kept = service.create_session(alice, visibility="private")
    archived = service.create_session(alice, visibility="public")
    service.archive(archived, alice)
    service.create_session(bob, visibility="public")

    page = service.list_history(alice)

    assert [s.session_id for s in page.items] == [kept]
    assert page.next_cursor is None


def test_public_feed_lists_public_sessions_of_everyone(
    service: SessionService, alice: AccessContext, bob: AccessContext
) -> None:
    alice_public = service.create_session(alice, visibility="public")
    service.create_session(alice, visibility="private")
    bob_public = service.create_session(bob, visibility="public")

    def fetch(cursor: str | None) -> tuple[list[SessionSummary], str | None]:
        page = service.list_public(bob, limit=1, cursor=cursor)
        return page.items, page.next_cursor

    assert _all_pages(fetch) == [bob_public, alice_public]
    owners = {s.owner_name for s in service.list_public(bob).items}
    assert owners == {"Alice Full", "Bob Restricted"}


def test_recording_a_query_moves_session_to_top_of_history(
    service: SessionService, alice: AccessContext
) -> None:
    older = service.create_session(alice, visibility="private")
    service.create_session(alice, visibility="private")

    service.record_search(older, alice, SearchRequest(query="continue"), NO_RESULTS)

    assert service.list_history(alice).items[0].session_id == older


def test_tampered_cursor_is_rejected(service: SessionService, alice: AccessContext) -> None:
    with pytest.raises(InvalidCursor):
        service.list_history(alice, cursor="garbage")


# --- popular searches ------------------------------------------------------------------------


def test_popular_searches_aggregate_case_and_whitespace_variants_of_public_queries(
    service: SessionService, alice: AccessContext, bob: AccessContext
) -> None:
    alice_public = service.create_session(alice, visibility="public")
    bob_public = service.create_session(bob, visibility="public")
    private = service.create_session(alice, visibility="private")
    for session_id, owner, query in [
        (alice_public, alice, "Contract renewals"),
        (alice_public, alice, "  contract   RENEWALS "),
        (bob_public, bob, "contract\trenewals"),
        (bob_public, bob, "incident report"),
        (private, alice, "contract renewals"),  # private: never counted
        (private, alice, "secret project"),
    ]:
        service.record_search(session_id, owner, SearchRequest(query=query), NO_RESULTS)

    service.refresh_popular_searches()
    popular = service.popular_searches(limit=10)

    assert [(p.query, p.count) for p in popular] == [
        ("contract renewals", 3),
        ("incident report", 1),
    ]
    live = service.popular_searches(limit=10, window_days=7)
    assert [(p.query, p.count) for p in live] == [("contract renewals", 3), ("incident report", 1)]


def test_popular_searches_refresh_when_stale(
    migrated_engine: Engine, service: SessionService, alice: AccessContext
) -> None:
    session_id = service.create_session(alice, visibility="public")
    service.record_search(session_id, alice, SearchRequest(query="fresh query"), NO_RESULTS)
    with migrated_engine.begin() as conn:
        conn.execute(
            text(
                "UPDATE sessions.mv_refresh_log SET refreshed_at = now() - interval '11 minutes' "
                "WHERE view_name = 'mv_popular_searches'"
            )
        )

    popular = service.popular_searches()

    assert [p.query for p in popular] == ["fresh query"]


# --- migration -------------------------------------------------------------------------------


def _sessions_relations(engine: Engine) -> set[str]:
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
                "WHERE n.nspname = 'sessions' AND c.relkind IN ('r', 'm')"
            )
        ).scalars()
        return set(rows)


def test_migration_0005_downgrades_fully_and_upgrades_again(
    migrated_engine: Engine, alembic_config: Config
) -> None:
    expected = {
        "search_sessions",
        "session_queries",
        "session_files",
        "mv_popular_searches",
        "mv_refresh_log",
    }
    assert _sessions_relations(migrated_engine) >= expected

    command.downgrade(alembic_config, "0004")
    try:
        assert not _sessions_relations(migrated_engine)
    finally:
        command.upgrade(alembic_config, "head")

    assert _sessions_relations(migrated_engine) >= expected
