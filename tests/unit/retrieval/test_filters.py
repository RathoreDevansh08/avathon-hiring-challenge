"""Filter compiler: SearchFilters + AccessContext -> one SQL statement, ACL first, bound params."""

from datetime import UTC, date, datetime
from typing import Any, get_args
from uuid import UUID

import pytest
from sqlalchemy import ColumnElement, select
from sqlalchemy.dialects import postgresql

from knowledge_assistant.identity import AccessContext
from knowledge_assistant.ingestion import ROLES_BY_SUBTYPE, DateKind, Role, SubType
from knowledge_assistant.retrieval.filters import (
    ATTRIBUTE_SPECS,
    acl_clause,
    attribute_documents,
    compile_filters,
    day_bounds,
)
from knowledge_assistant.retrieval.models import (
    AttrKey,
    DateFilter,
    PersonFilter,
    RelatedFilter,
    SearchFilters,
)
from knowledge_assistant.retrieval.schema import chunks, documents

USER = UUID("00000000-0000-0000-0000-000000000001")
SESSION = UUID("00000000-0000-0000-0000-0000000000aa")
CTX = AccessContext(
    user_id=USER,
    username="priya.nair",
    person_id="person:priya.nair",
    display_name="Priya Nair",
    team_ids=frozenset({"legal-procurement"}),
    access_item_ids=frozenset({"mtg-voltix-renewal", "chan-grid-ops"}),
)
INJECTION = "x'); DROP TABLE docs.documents; --"


def _sql(clause: ColumnElement[bool]) -> str:
    stmt = select(documents.c.doc_id).where(clause)
    return str(stmt.compile(dialect=postgresql.dialect()))


def _params(clause: ColumnElement[bool]) -> dict[str, Any]:
    stmt = select(documents.c.doc_id).where(clause)
    return dict(stmt.compile(dialect=postgresql.dialect()).params)


def _where(filters: SearchFilters, **kw: Any) -> str:
    return _sql(compile_filters(filters, CTX, **kw).doc_where())


def test_acl_is_first_clause_of_every_compiled_filter() -> None:
    compiled = compile_filters(
        SearchFilters(sub_types=[SubType.MEETING], topics=["topic:pricing"]), CTX
    )
    first = _sql(compiled.doc_clauses[0])
    assert "documents.access_item_ids && " in first
    where = _where(SearchFilters(sub_types=[SubType.MEETING]))
    assert where.index("access_item_ids &&") < where.index("sub_type IN")


def test_acl_binds_the_context_items_as_a_parameter() -> None:
    params = _params(acl_clause(CTX))
    assert sorted(CTX.access_item_ids) in params.values()


def test_empty_filters_compile_to_acl_only() -> None:
    compiled = compile_filters(SearchFilters(), CTX)
    assert len(compiled.doc_clauses) == 1
    assert compiled.chunk_clauses == ()


def test_session_uploads_are_owner_and_session_scoped() -> None:
    sql = _sql(acl_clause(CTX, session_id=SESSION))
    assert "access_item_ids &&" in sql
    assert "owner_user_id =" in sql
    assert "session_id =" in sql
    assert " OR " in sql


def test_scope_team_and_personal() -> None:
    team = _where(SearchFilters(scope="team"))
    assert "owning_team IN" in team
    personal = _where(SearchFilters(scope="personal"))
    assert "person_ids @>" in personal


def test_scope_team_without_teams_matches_nothing() -> None:
    no_team = CTX.model_copy(update={"team_ids": frozenset()})
    sql = _sql(compile_filters(SearchFilters(scope="team"), no_team).doc_where())
    assert "false" in sql.lower()


def test_person_without_roles_uses_the_array() -> None:
    sql = _where(SearchFilters(people=[PersonFilter(person_id="person:rahul.mehta")]))
    assert "person_ids @>" in sql
    assert "doc_people" not in sql


def test_person_with_roles_uses_exists_on_doc_people() -> None:
    sql = _where(
        SearchFilters(people=[PersonFilter(person_id="person:rahul.mehta", roles=[Role.ATTENDEE])])
    )
    assert "EXISTS (SELECT" in sql
    assert "doc_people.role IN" in sql


def test_document_date_kinds_use_columns_and_others_use_doc_dates() -> None:
    event = _where(SearchFilters(dates=[DateFilter(kind=DateKind.EVENT, from_=date(2026, 1, 1))]))
    assert "documents.event_at >=" in event
    assert "doc_dates" not in event
    expiry = _where(SearchFilters(dates=[DateFilter(kind=DateKind.EXPIRY, to=date(2026, 6, 1))]))
    assert "doc_dates.kind =" in expiry
    assert "doc_dates.at <" in expiry


def test_day_bounds_are_half_open_and_inclusive_of_to() -> None:
    start, end = day_bounds(date(2026, 2, 1), date(2026, 2, 28))
    assert start == datetime(2026, 2, 1, tzinfo=UTC)
    assert end == datetime(2026, 3, 1, tzinfo=UTC)
    assert day_bounds(None, None) == (None, None)


def test_in_and_array_filters() -> None:
    sql = _where(
        SearchFilters(
            formats=["pdf"],
            categories=["enterprise"],
            source_systems=["sharepoint"],
            containers=["chan-grid-ops"],
            teams=["grid-ops"],
            topics=["topic:outage-handling"],
            entities=["org:voltix"],
            sensitivity=["internal"],
            latest_only=True,
            doc_ids=["ENT-CON-003"],
        )
    )
    for fragment in (
        "documents.format IN",
        "documents.category IN",
        "documents.source_system IN",
        "documents.container_id IN",
        "documents.owning_team IN",
        "documents.topic_ids &&",
        "documents.entity_ids &&",
        "documents.sensitivity IN",
        "documents.is_latest IS true",
        "documents.doc_id IN",
    ):
        assert fragment in sql, fragment


def test_speakers_are_a_chunk_level_clause() -> None:
    compiled = compile_filters(SearchFilters(speakers=["person:anna.berg"]), CTX)
    assert len(compiled.chunk_clauses) == 1
    stmt = select(chunks.c.chunk_id).where(compiled.chunk_clauses[0])
    assert "chunks.speakers &&" in str(stmt.compile(dialect=postgresql.dialect()))


def test_attribute_filter_uses_jsonb_containment_and_subtype_guard() -> None:
    sql = _where(SearchFilters(attributes={"contract.status": "active"}))
    assert "documents.attributes @>" in sql
    assert "documents.sub_type IN" in sql


def test_attribute_documents_scalar_and_array_keys() -> None:
    assert attribute_documents("sop.status", "active") == [{"status": "active"}]
    assert attribute_documents("github.state", ["open", "merged"]) == [
        {"state": "open"},
        {"state": "merged"},
    ]
    assert attribute_documents("github.labels", "bug") == [{"labels": ["bug"]}]


def test_attribute_specs_cover_exactly_the_allow_list() -> None:
    assert set(ATTRIBUTE_SPECS) == set(get_args(AttrKey))


def test_related_requires_resolution_first() -> None:
    filters = SearchFilters(related=RelatedFilter(doc_id="ENT-CON-003"))
    with pytest.raises(ValueError, match="resolved"):
        compile_filters(filters, CTX)
    sql = _where(filters, related_doc_ids=["COL-TMS-017"])
    assert "documents.doc_id IN" in sql


def test_user_input_never_appears_in_sql_text() -> None:
    filters = SearchFilters(
        people=[PersonFilter(person_id=INJECTION, roles=[Role.AUTHOR])],
        containers=[INJECTION],
        topics=[INJECTION],
        speakers=[INJECTION],
        attributes={"github.repo": INJECTION},
        doc_ids=[INJECTION],
    )
    compiled = compile_filters(filters, CTX, related_doc_ids=[INJECTION])
    assert INJECTION not in _sql(compiled.doc_where())
    stmt = select(chunks.c.chunk_id).where(compiled.chunk_where())
    assert INJECTION not in str(stmt.compile(dialect=postgresql.dialect()))


@pytest.mark.parametrize(
    ("sub_type", "role"),
    [(st, role) for st, roles in ROLES_BY_SUBTYPE.items() for role in sorted(roles)],
)
def test_every_role_of_every_sub_type_compiles(sub_type: SubType, role: Role) -> None:
    sql = _where(
        SearchFilters(
            sub_types=[sub_type],
            people=[PersonFilter(person_id="person:x", roles=[role])],
        )
    )
    assert "doc_people.role IN" in sql


@pytest.mark.parametrize("kind", list(DateKind))
def test_every_date_kind_compiles(kind: DateKind) -> None:
    sql = _where(SearchFilters(dates=[DateFilter(kind=kind, from_=date(2026, 1, 1))]))
    assert ">=" in sql
