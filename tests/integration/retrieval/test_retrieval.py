"""Retrieval against real Postgres + Neo4j: ACL property, every filter, DATA-MODEL §8, PROFILE.

Needs the `docs` schema (ingestion migration 0004) and the compose services.
"""

from datetime import date
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
import yaml
from neo4j import Driver, Query
from sqlalchemy import Engine, select

from knowledge_assistant.identity import AccessContext
from knowledge_assistant.ingestion import ROLES_BY_SUBTYPE, DateKind, LinkType, Role, SubType
from knowledge_assistant.retrieval import cypher
from knowledge_assistant.retrieval.models import (
    DateFilter,
    GraphResult,
    PersonFilter,
    RelatedFilter,
    SearchFilters,
    SearchRequest,
)
from knowledge_assistant.retrieval.schema import doc_people, documents
from knowledge_assistant.retrieval.service import RetrievalService

pytestmark = pytest.mark.integration

PREFIX = "RTV-"
USERNAMES = ["anna.berg", "li.wei", "nobody", "priya.nair", "rahul.mehta"]  # conftest.USERS

REPO_ROOT = Path(__file__).resolve().parents[3]
ALL_ACCESS = AccessContext(
    user_id=uuid4(),
    username="anna.berg",
    person_id="person:anna.berg",
    display_name="Anna Berg",
    team_ids=frozenset({"grid-ops"}),
    access_item_ids=frozenset({"ai-legal", "ai-ops", "ai-eng"}),
)
FIXTURE_QUERIES = [
    "Voltix renewal notice",
    "inverter firmware outage",
    "outage handling procedure",
    "billing design invoices",
    "what did Rahul say about pricing",
    "RTV-SEC-001 side letter discount",
    "#grid-ops Anna rollback",
    "who worked on Atlas",
]


def _golden_queries(limit: int = 25) -> list[str]:
    path = REPO_ROOT / "eval" / "golden_queries.yaml"
    if not path.exists():
        return []
    data: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    items = data.get("queries", []) if isinstance(data, dict) else data or []
    out = []
    for item in items:
        if isinstance(item, dict):
            text = item.get("query") or item.get("question")
            if isinstance(text, str) and 0 < len(text) <= 500:
                out.append(text)
    return out[:limit]


QUERIES = FIXTURE_QUERIES + _golden_queries()


def _db_visible(engine: Engine, ctx: AccessContext) -> tuple[set[str], set[str]]:
    """(visible, invisible) doc ids across the whole test database, by the ACL definition."""
    with engine.connect() as conn:
        rows = conn.execute(select(documents.c.doc_id, documents.c.access_item_ids)).all()
    visible = {r.doc_id for r in rows if set(r.access_item_ids or []) & ctx.access_item_ids}
    return visible, {r.doc_id for r in rows} - visible


def _ids(
    service: RetrievalService, filters: SearchFilters, ctx: AccessContext = ALL_ACCESS
) -> set[str]:
    req = SearchRequest(
        query="voltix outage billing renewal", mode="semantic", k=50, filters=filters
    )
    return {
        h.doc_id for h in service.search_documents(req, ctx).hits if h.doc_id.startswith(PREFIX)
    }


# --- ACL property ----------------------------------------------------------------------------


@pytest.mark.parametrize("username", USERNAMES)
@pytest.mark.parametrize("mode", ["fts", "semantic", "hybrid"])
def test_acl_property_search_never_returns_or_mentions_invisible_docs(
    service: RetrievalService, migrated_engine: Engine, world: Any, username: str, mode: str
) -> None:
    ctx = world.users[username]
    visible, invisible = _db_visible(migrated_engine, ctx)
    for query in QUERIES:
        for expand, rerank in ((False, False), (True, True)):
            req = SearchRequest(query=query, mode=mode, k=50, graph_expand=expand, rerank=rerank)
            docs = service.search_documents(req, ctx)
            chunks = service.retrieve_chunks(req, ctx)
            returned = {h.doc_id for h in docs.hits} | {h.doc_id for h in chunks.hits}
            assert returned <= visible, (query, returned - visible)
            for match in [h.match for h in docs.hits] + [h.match for h in chunks.hits]:
                path = match.graph_path or ""
                assert not any(doc_id in path for doc_id in invisible), (query, path)


def _template_cases(world: Any) -> list[tuple[str, dict[str, Any]]]:
    cases: list[tuple[str, dict[str, Any]]] = []
    for d in world.corpus:
        cases += [
            ("related_docs", {"doc_id": d.doc_id, "hops": 3}),
            ("people_for", {"doc_id": d.doc_id}),
            ("thread_or_series", {"doc_id": d.doc_id}),
            ("version_chain", {"doc_id": d.doc_id}),
        ]
    for eid in world.entities:
        cases += [
            ("docs_by_entity", {"entity_ids": [eid]}),
            ("people_for", {"entity_id": eid}),
            ("timeline", {"entity_id": eid}),
            ("decisions", {"entity_ids": [eid]}),
            ("action_items", {"entity_ids": [eid]}),
        ]
    for pid in world.people:
        cases += [("docs_by_person", {"person_id": pid}), ("action_items", {"owner": pid})]
    cases += [("decisions", {}), ("action_items", {"status": "open"})]
    return cases


def _assert_graph_result_visible(
    result: GraphResult, visible: set[str], invisible: set[str]
) -> None:
    assert set(result.doc_ids) <= visible
    for gp in result.paths:
        assert gp.doc_id in visible
        assert not any(doc_id in gp.path for doc_id in invisible), gp.path
    for row in result.rows:
        if "doc_id" in row:
            assert row["doc_id"] in visible
        for doc_id in row.get("doc_ids", []):
            assert doc_id in visible


@pytest.mark.parametrize("username", USERNAMES)
def test_acl_property_every_graph_template(
    service: RetrievalService, migrated_engine: Engine, world: Any, username: str
) -> None:
    ctx = world.users[username]
    visible, invisible = _db_visible(migrated_engine, ctx)
    for template, params in _template_cases(world):
        result = service.graph_query(template, params, ctx)
        _assert_graph_result_visible(result, visible, invisible)


def test_a_path_through_an_invisible_doc_is_never_followed(
    service: RetrievalService, world: Any
) -> None:
    anna = world.users["anna.berg"]  # sees TMS-001 and SOP-002, not SEC-001 that links them
    result = service.graph_query("related_docs", {"doc_id": "RTV-TMS-001", "hops": 3}, anna)
    assert "RTV-SOP-002" not in result.doc_ids
    assert all("RTV-SEC-001" not in p.path for p in result.paths)


def test_outcomes_follow_their_documents_acl(service: RetrievalService, world: Any) -> None:
    priya = world.users["priya.nair"]
    decisions = service.graph_query("decisions", {"entity_ids": ["org:voltix"]}, priya)
    assert {r["id"] for r in decisions.rows} == {"RTV-DEC-1"}
    sql_decisions = service.list_decisions(priya, entities=["org:voltix"])
    assert {d.id for d in sql_decisions} == {"RTV-DEC-1"}
    items = service.list_action_items(priya, owner="person:priya.nair")
    assert {i.id for i in items if i.id.startswith(PREFIX)} == {"RTV-AI-1"}


def test_resolve_mentions_never_confirms_invisible_docs(
    service: RetrievalService, world: Any
) -> None:
    refs = service.resolve_mentions(
        "what does RTV-SEC-001 say about Voltix", world.users["priya.nair"]
    )
    assert [r.id for r in refs] == ["org:voltix"]


def test_filter_options_count_only_visible_docs(service: RetrievalService, world: Any) -> None:
    options = service.list_filter_options(world.users["anna.berg"])
    containers = {f.value: f.count for f in options.containers}
    assert containers.get("sp-ops") == 2
    assert "sp-secret" not in containers
    assert "sp-legal" not in containers
    assert service.list_filter_options(world.users["nobody"]).sub_types == []


# --- every filter on its own --------------------------------------------------------------


FILTER_CASES: list[tuple[str, SearchFilters, set[str]]] = [
    ("person any role", SearchFilters(people=[PersonFilter(person_id="person:rahul.mehta")]),
     {"RTV-MTG-001", "RTV-PRS-001", "RTV-EML-001"}),
    ("person with role",
     SearchFilters(people=[PersonFilter(person_id="person:rahul.mehta", roles=[Role.ATTENDEE])]),
     {"RTV-MTG-001"}),
    ("expiry date", SearchFilters(dates=[DateFilter(kind=DateKind.EXPIRY, to=date(2026, 6, 1))]),
     {"RTV-CON-001"}),
    ("event date", SearchFilters(dates=[DateFilter(from_=date(2026, 2, 1), to=date(2026, 3, 31))]),
     {"RTV-MTG-001", "RTV-TMS-001", "RTV-PRS-001", "RTV-EML-001"}),
    ("scope team", SearchFilters(scope="team"), {"RTV-TMS-001", "RTV-SOP-001", "RTV-SOP-002"}),
    ("scope personal", SearchFilters(scope="personal"),
     {"RTV-CON-001", "RTV-MTG-001", "RTV-TMS-001", "RTV-SOP-002"}),
    ("formats", SearchFilters(formats=["pdf"]), {"RTV-CON-001"}),
    ("categories", SearchFilters(categories=["knowledge"]), {"RTV-PRS-001"}),
    ("sub_types", SearchFilters(sub_types=[SubType.SOP]), {"RTV-SOP-001", "RTV-SOP-002"}),
    ("source_systems", SearchFilters(source_systems=["github"]), {"RTV-PRS-001"}),
    ("containers", SearchFilters(containers=["sp-ops"]), {"RTV-SOP-001", "RTV-SOP-002"}),
    ("teams", SearchFilters(teams=["platform-eng"]), {"RTV-DES-001", "RTV-PRS-001"}),
    ("topics", SearchFilters(topics=["topic:outage-handling"]),
     {"RTV-TMS-001", "RTV-SOP-001", "RTV-SOP-002"}),
    ("entities", SearchFilters(entities=["org:voltix"]),
     {"RTV-CON-001", "RTV-MTG-001", "RTV-EML-001"}),
    ("speakers", SearchFilters(speakers=["person:anna.berg"]), {"RTV-TMS-001"}),
    ("contract.status", SearchFilters(attributes={"contract.status": "active"}), {"RTV-CON-001"}),
    ("github.state", SearchFilters(attributes={"github.state": "open"}), {"RTV-PRS-001"}),
    ("github.labels", SearchFilters(attributes={"github.labels": ["billing"]}), {"RTV-PRS-001"}),
    ("sop.status", SearchFilters(attributes={"sop.status": "active"}), {"RTV-SOP-002"}),
    ("design_doc.status", SearchFilters(attributes={"design_doc.status": "approved"}),
     {"RTV-DES-001"}),
    ("sensitivity", SearchFilters(sensitivity=["confidential"]), {"RTV-CON-001"}),
    ("latest_only", SearchFilters(sub_types=[SubType.SOP], latest_only=True), {"RTV-SOP-002"}),
    ("related", SearchFilters(
        related=RelatedFilter(doc_id="RTV-PRS-001", link_types=[LinkType.IMPLEMENTS])),
     {"RTV-DES-001"}),
    ("doc_ids", SearchFilters(doc_ids=["RTV-MTG-001", "RTV-SEC-001"]), {"RTV-MTG-001"}),
    ("session uploads", SearchFilters(session_id=uuid4(), doc_ids=["RTV-MTG-001"]),
     {"RTV-MTG-001"}),
]  # fmt: skip


@pytest.mark.parametrize(
    ("name", "filters", "expected"), FILTER_CASES, ids=[c[0] for c in FILTER_CASES]
)
def test_each_filter_on_its_own(
    service: RetrievalService, name: str, filters: SearchFilters, expected: set[str]
) -> None:
    assert _ids(service, filters) == expected


def test_filters_combine_with_and(service: RetrievalService) -> None:
    filters = SearchFilters(
        sub_types=[SubType.MEETING],
        entities=["org:voltix"],
        people=[PersonFilter(person_id="person:rahul.mehta", roles=[Role.ATTENDEE])],
        topics=["topic:pricing"],
    )
    assert _ids(service, filters) == {"RTV-MTG-001"}
    filters.categories = ["enterprise"]
    assert _ids(service, filters) == set()


@pytest.mark.parametrize(
    ("sub_type", "role"),
    [(st, r) for st, roles in ROLES_BY_SUBTYPE.items() for r in sorted(roles)],
)
def test_every_role_of_every_sub_type_filters_by_doc_people(
    service: RetrievalService, migrated_engine: Engine, world: Any, sub_type: SubType, role: Role
) -> None:
    for person_id in world.people:
        filters = SearchFilters(
            sub_types=[sub_type], people=[PersonFilter(person_id=person_id, roles=[role])]
        )
        got = _ids(service, filters)
        expected = {
            d.doc_id
            for d in world.corpus
            if d.sub_type == sub_type
            and (person_id, str(role)) in d.people
            and d.doc_id in world.visible(ALL_ACCESS)
        }
        assert got == expected, (sub_type, role, person_id)
        with migrated_engine.connect() as conn:
            for doc_id in got:
                assert conn.execute(
                    select(doc_people.c.doc_id).where(
                        doc_people.c.doc_id == doc_id,
                        doc_people.c.person_id == person_id,
                        doc_people.c.role == str(role),
                    )
                ).first()


# --- DATA-MODEL §8 examples ---------------------------------------------------------------


def test_emails_from_priya_last_week(service: RetrievalService) -> None:
    filters = SearchFilters(
        sub_types=[SubType.EMAIL_THREAD],
        people=[PersonFilter(person_id="person:priya.nair", roles=[Role.SENDER])],
        dates=[DateFilter(from_=date(2026, 2, 9), to=date(2026, 2, 15))],
    )
    assert _ids(service, filters) == {"RTV-EML-001"}


def test_meetings_rahul_attended_about_voltix(service: RetrievalService) -> None:
    filters = SearchFilters(
        sub_types=[SubType.MEETING],
        entities=["org:voltix"],
        people=[PersonFilter(person_id="person:rahul.mehta", roles=[Role.ATTENDEE])],
    )
    assert _ids(service, filters) == {"RTV-MTG-001"}


def test_contracts_expiring_before_june(service: RetrievalService) -> None:
    filters = SearchFilters(
        sub_types=[SubType.CONTRACT],
        dates=[DateFilter(kind=DateKind.EXPIRY, to=date(2026, 6, 1))],
    )
    assert _ids(service, filters) == {"RTV-CON-001"}


def test_active_sops_for_outage_handling(service: RetrievalService) -> None:
    filters = SearchFilters(
        sub_types=[SubType.SOP],
        attributes={"sop.status": "active"},
        topics=["topic:outage-handling"],
        latest_only=True,
    )
    assert _ids(service, filters) == {"RTV-SOP-002"}


def test_what_did_anna_say_in_grid_ops_about_inverter_firmware(service: RetrievalService) -> None:
    filters = SearchFilters(
        containers=["chan-grid-ops"],
        speakers=["person:anna.berg"],
        entities=["sys:inverter-firmware"],
    )
    req = SearchRequest(query="inverter firmware", mode="fts", filters=filters, k=10)
    chunks = service.retrieve_chunks(req, ALL_ACCESS).hits
    assert [c.chunk_id for c in chunks] == ["RTV-TMS-001#0"]
    assert chunks[0].speakers == ["person:anna.berg"]


def test_open_prs_that_implement_the_billing_design(service: RetrievalService) -> None:
    filters = SearchFilters(
        sub_types=[SubType.GITHUB_PR],
        attributes={"github.state": "open"},
        related=RelatedFilter(doc_id="RTV-DES-001", link_types=[LinkType.IMPLEMENTS]),
    )
    assert _ids(service, filters) == {"RTV-PRS-001"}


def test_everything_related_to_the_voltix_contract(service: RetrievalService) -> None:
    result = service.graph_query("related_docs", {"doc_id": "RTV-CON-001", "hops": 2}, ALL_ACCESS)
    assert "RTV-MTG-001" in result.doc_ids
    assert "RTV-SEC-001" not in result.doc_ids
    path = next(p.path for p in result.paths if p.doc_id == "RTV-MTG-001")
    assert path == "RTV-CON-001 <- DISCUSSES <- RTV-MTG-001"


def test_what_was_decided_about_voltix(service: RetrievalService) -> None:
    result = service.graph_query(
        "decisions",
        {"entity_ids": ["org:voltix"], "from": date(2026, 1, 1), "to": date(2026, 3, 31)},
        ALL_ACCESS,
    )
    assert {r["id"] for r in result.rows} == {"RTV-DEC-1"}


def test_my_open_action_items_due_this_month(service: RetrievalService, world: Any) -> None:
    priya = world.users["priya.nair"]
    items = service.list_action_items(
        priya,
        owner=priya.person_id,
        status="open",
        due_from=date(2026, 2, 1),
        due_to=date(2026, 2, 28),
    )
    assert [i.id for i in items] == ["RTV-AI-1"]
    graph = service.graph_query("action_items", {"owner": priya.person_id, "status": "open"}, priya)
    assert {r["id"] for r in graph.rows} == {"RTV-AI-1"}


def test_who_worked_on_atlas(service: RetrievalService) -> None:
    result = service.graph_query("people_for", {"entity_id": "proj:atlas"}, ALL_ACCESS)
    people = {r["person_id"]: r for r in result.rows}
    assert people["person:li.wei"]["weight"] == 2
    assert "reviewer" in people["person:rahul.mehta"]["roles"]


def test_latest_version_and_supersede_demotion(service: RetrievalService) -> None:
    chain = service.graph_query("version_chain", {"doc_id": "RTV-SOP-001"}, ALL_ACCESS)
    latest = {r["doc_id"]: r["is_latest"] for r in chain.rows}
    assert latest == {"RTV-SOP-001": False, "RTV-SOP-002": True}
    req = SearchRequest(
        query="outage handling procedure escalate duty manager",
        mode="fts",
        filters=SearchFilters(sub_types=[SubType.SOP]),
    )
    hits = service.search_documents(req, ALL_ACCESS).hits
    assert [h.doc_id for h in hits] == ["RTV-SOP-002", "RTV-SOP-001"]


def test_hybrid_graph_anchor_and_expansion_explain_themselves(service: RetrievalService) -> None:
    req = SearchRequest(query="terms agreed with Voltix", k=10, graph_expand=True)
    hits = service.search_documents(req, ALL_ACCESS).hits
    anchored = [h for h in hits if h.match.graph_anchor == "Voltix"]
    assert anchored
    assert all(h.match.graph_path for h in anchored)


def test_supernode_topics_are_not_traversed(service: RetrievalService) -> None:
    # DES-001 and CON-001 share only 'topic:rtv-update' (degree 60).
    reached = service._graph.walk(["RTV-DES-001"], ALL_ACCESS, hops=1, link_types=[], shared=True)
    assert "RTV-CON-001" not in reached


def test_fts_snippet_uses_ts_headline(service: RetrievalService) -> None:
    req = SearchRequest(query="inverter firmware", mode="fts", k=5)
    hits = service.search_documents(req, ALL_ACCESS).hits
    assert hits[0].doc_id == "RTV-TMS-001"
    assert "<b>" in hits[0].snippet


def test_retrieval_events_are_recorded(service: RetrievalService, events: list[Any]) -> None:
    service.search_documents(SearchRequest(query="Voltix", k=5), ALL_ACCESS)
    assert events[-1].latency_ms_by_stage["total"] > 0


# --- PROFILE: index-backed starts, no AllNodesScan ------------------------------------------

PROFILE_PARAMS: dict[str, Any] = {
    "acl": sorted(ALL_ACCESS.access_item_ids),
    "frontier": ["RTV-CON-001"],
    "link_types": [str(t) for t in LinkType],
    "per_node": 25,
    "per_hop": 200,
    "max_degree": 50,
    "entity_ids": ["org:voltix"],
    "roles": [],
    "sub_types": [],
    "date_from": None,
    "date_to": None,
    "limit": 50,
    "person_id": "person:rahul.mehta",
    "rel_types": list(cypher.PERSON_DOC_RELS),
    "sent_to_kinds": ["to", "cc"],
    "doc_id": "RTV-MTG-001",
    "containers": [],
    "owner": None,
    "status": None,
    "due_from": None,
    "due_to": None,
    "container_id": "chan-grid-ops",
}
PROFILED = [
    "EXPAND_LINKS",
    "EXPAND_SHARED",
    "DOCS_BY_ENTITY",
    "TIMELINE",
    "DOCS_BY_PERSON",
    "PEOPLE_FOR_DOC",
    "PEOPLE_FOR_ENTITY",
    "DECISIONS_BY_ENTITY",
    "ACTION_ITEMS_BY_ENTITY",
    "THREAD_OR_SERIES",
    "VERSION_CHAIN",
    "DOCS_IN_CONTAINER",
]


def _operators(plan: Any) -> list[str]:
    if not plan:
        return []
    ops = [str(plan.get("operatorType", ""))]
    for child in plan.get("children", []):
        ops += _operators(child)
    return ops


@pytest.mark.parametrize("name", PROFILED)
def test_template_profile_has_no_all_nodes_scan(
    corpus: None, neo4j_driver: Driver, name: str
) -> None:
    query = "PROFILE " + getattr(cypher, name)
    with neo4j_driver.session() as session:
        summary = session.run(Query(query, timeout=2.0), PROFILE_PARAMS).consume()
    operators = _operators(summary.profile)
    assert operators
    assert not any("AllNodesScan" in op for op in operators), operators
