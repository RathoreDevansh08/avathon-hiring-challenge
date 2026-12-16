"""End-to-end ingestion of the fixture corpus (tests/fixtures/corpus) with a fake LLM + embedder.

Uses the `<db>_test` Postgres database and the compose Neo4j. Every fixture id is unique to the
fixture (`FIX-*` docs, `fx.*` people, `fx-*` containers), and only those nodes are cleaned up, so
the shared dev graph is left alone.
"""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from neo4j import Driver
from sqlalchemy import Engine, text

from knowledge_assistant.ingestion.graph_store import GraphStore, diff_projection
from knowledge_assistant.ingestion.service import IngestionService
from knowledge_assistant.platform import FakeEmbedder, FakeLLM, create_neo4j_driver, get_settings
from knowledge_assistant.sample_data import SeedData

pytestmark = pytest.mark.integration

CORPUS = Path(__file__).resolve().parents[2] / "fixtures" / "corpus"
RAW = CORPUS / "raw"
FIXTURE_PEOPLE = ("person:fx.", "ext:k.brandt@fixvolt.example")
FIXTURE_ENTITIES = ("org:fixvolt", "proj:fx-orion", "sys:fx-billing", "sys:fx-inverter-firmware")


def _fake_llm() -> FakeLLM:
    replies = json.loads((CORPUS / "extractions.json").read_text(encoding="utf-8"))
    return FakeLLM({f"Document id: {doc_id}": json.dumps(r) for doc_id, r in replies.items()})


def _clean_pg(engine: Engine) -> None:
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM docs.documents WHERE doc_id LIKE 'FIX-%'"))
        conn.execute(
            text("DELETE FROM docs.people WHERE person_id LIKE 'person:fx.%' OR person_id = :ext"),
            {"ext": FIXTURE_PEOPLE[1]},
        )
        conn.execute(
            text("DELETE FROM docs.entities WHERE entity_id = ANY(:ids)"),
            {"ids": list(FIXTURE_ENTITIES)},
        )
        conn.execute(text("DELETE FROM docs.extraction_cache"))


def _clean_graph(store: GraphStore) -> None:
    store.run(
        "MATCH (d:Document) WHERE d.doc_id STARTS WITH 'FIX-' "
        "OPTIONAL MATCH (d)-[:HAS_ACTION|DECIDED]->(o) DETACH DELETE d, o"
    )
    store.run(
        "MATCH (n) WHERE n.person_id STARTS WITH 'person:fx.' OR n.person_id = $ext "
        "OR n.entity_id IN $entities OR n.container_id STARTS WITH 'fx-' "
        "OR n.team_id STARTS WITH 'fx-' OR n.thread_id STARTS WITH 'fx-' DETACH DELETE n",
        ext=FIXTURE_PEOPLE[1],
        entities=list(FIXTURE_ENTITIES),
    )


@pytest.fixture(scope="module")
def driver() -> Iterator[Driver]:
    settings = get_settings()
    neo4j = create_neo4j_driver(
        settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password.get_secret_value()
    )
    yield neo4j
    neo4j.close()


@pytest.fixture(scope="module")
def ingested(migrated_engine: Engine, driver: Driver) -> Iterator[dict[str, Any]]:
    store = GraphStore(driver)
    _clean_pg(migrated_engine)
    _clean_graph(store)
    llm = _fake_llm()
    service = IngestionService(
        engine=migrated_engine,
        driver=driver,
        llm=llm,
        embedder=FakeEmbedder(384),
        seed=SeedData.model_validate_json((CORPUS / "seed.json").read_text(encoding="utf-8")),
    )
    report = service.run(RAW)
    yield {"service": service, "report": report, "llm": llm, "store": store}
    _clean_graph(store)
    _clean_pg(migrated_engine)


def _rows(engine: Engine, sql: str, **params: Any) -> list[tuple[Any, ...]]:
    with engine.connect() as conn:
        return [tuple(r) for r in conn.execute(text(sql), params).all()]


# --- report ----------------------------------------------------------------------------------


def test_report_counts_failures_and_drops(ingested: dict[str, Any]) -> None:
    report = ingested["report"]
    assert report.processed == 10
    assert [f.doc_id for f in report.failed] == ["FIX-SPD-001"]  # corrupted PDF, run continued
    assert "parse failed" in report.failed[0].reason
    assert not report.ok
    assert report.by_sub_type == {
        "email_thread": 2,
        "teams_thread": 1,
        "meeting": 2,
        "contract": 1,
        "sop": 2,
        "github_issue": 1,
        "github_pr": 1,
    }
    assert report.dropped_extractions == 1  # contract renewal date not in its evidence
    assert report.provisional_entities == []
    assert len(ingested["llm"].calls) == 10
    assert all(call.tier == "fast" and call.temperature == 0.0 for call in ingested["llm"].calls)
    assert report.field_coverage["contract"]["role:signatory"] == 100.0
    assert report.field_coverage["contract"]["date:expiry"] == 100.0


def test_every_doc_has_chunks_topics_embeddings_and_event_at(
    ingested: dict[str, Any], migrated_engine: Engine
) -> None:
    rows = _rows(
        migrated_engine,
        "SELECT d.doc_id, cardinality(d.topic_ids), d.event_at IS NOT NULL, "
        "(SELECT count(*) FROM docs.chunks c WHERE c.doc_id = d.doc_id), "
        "(SELECT min(vector_dims(c.embedding)) FROM docs.chunks c WHERE c.doc_id = d.doc_id) "
        "FROM docs.documents d WHERE d.doc_id LIKE 'FIX-%' ORDER BY 1",
    )
    assert len(rows) == 10
    for doc_id, n_topics, has_event, n_chunks, dims in rows:
        assert n_topics >= 1, doc_id
        assert has_event, doc_id
        assert n_chunks >= 1, doc_id
        assert dims == 384, doc_id


# --- exact rows per kind ---------------------------------------------------------------------


def test_email_rows(ingested: dict[str, Any], migrated_engine: Engine) -> None:
    doc = _rows(
        migrated_engine,
        "SELECT category, container_kind, container_id, access_item_ids, person_ids, "
        "entity_ids, topic_ids, thread_id, attachment_ids, sensitivity, attributes "
        "FROM docs.documents WHERE doc_id = 'FIX-EML-001'",
    )[0]
    assert doc[:4] == ("collaboration", "mailbox_group", "fx-mail-legal", ["fx-mail-legal"])
    assert set(doc[4]) == {"person:fx.mira", "person:fx.tomas", "person:fx.ines"}
    assert set(doc[5]) == {"org:fixvolt", "proj:fx-orion"}
    assert doc[6] == ["contract-renewal"]
    assert doc[7:10] == ("fx-thread-renewal", ["FIX-CON-001"], "confidential")
    assert doc[10]["message_count"] == 2
    people = _rows(
        migrated_engine,
        "SELECT person_id, role, source FROM docs.doc_people WHERE doc_id = 'FIX-EML-001' "
        "ORDER BY 1, 2",
    )
    assert people == [
        ("person:fx.ines", "cc", "system"),
        ("person:fx.mira", "mentioned", "extracted"),
        ("person:fx.mira", "sender", "system"),
        ("person:fx.tomas", "recipient", "system"),
    ]
    actions = _rows(
        migrated_engine,
        "SELECT id, text, owner_person_id, status FROM docs.action_items "
        "WHERE doc_id = 'FIX-EML-001'",
    )
    # the owner isn't named in the evidence span, so it is cleared rather than guessed
    assert actions == [("FIX-EML-001:ai:1", "check the Orion budget", None, "open")]
    speakers = _rows(
        migrated_engine,
        "SELECT speakers FROM docs.chunks WHERE doc_id = 'FIX-EML-001' "
        "AND cardinality(speakers) > 0",
    )
    assert speakers == [(["person:fx.mira", "person:fx.tomas"],)]


def test_meeting_rows(ingested: dict[str, Any], migrated_engine: Engine) -> None:
    people = _rows(
        migrated_engine,
        "SELECT person_id, role, attrs, source FROM docs.doc_people "
        "WHERE doc_id = 'FIX-MTG-001' ORDER BY 1, 2",
    )
    assert people == [
        ("person:fx.ines", "absentee", {}, "system"),
        ("person:fx.mira", "organizer", {}, "system"),
        ("person:fx.tomas", "attendee", {"required": True, "attended": True}, "system"),
    ]
    decisions = _rows(
        migrated_engine,
        "SELECT id, text, decided_by_person_id, decided_at::date::text FROM docs.decisions "
        "WHERE doc_id = 'FIX-MTG-001'",
    )
    assert decisions == [
        ("FIX-MTG-001:dec:1", "renew for one more year", "person:fx.mira", "2026-02-10")
    ]
    actions = _rows(
        migrated_engine,
        "SELECT id, owner_person_id, due::text, status, lower(span) < upper(span) "
        "FROM docs.action_items WHERE doc_id = 'FIX-MTG-001'",
    )
    assert actions == [("FIX-MTG-001:ai:1", "person:fx.tomas", "2026-02-20", "open", True)]
    dates = _rows(
        migrated_engine,
        "SELECT kind, at::date::text, source FROM docs.doc_dates WHERE doc_id = 'FIX-MTG-001' "
        "AND kind = 'due'",
    )
    assert dates == [("due", "2026-02-20", "extracted")]
    chunks = _rows(
        migrated_engine,
        "SELECT speakers FROM docs.chunks WHERE doc_id = 'FIX-MTG-001' ORDER BY ord",
    )
    assert ["person:fx.mira", "person:fx.tomas"] in [c[0] for c in chunks]


def test_contract_rows(ingested: dict[str, Any], migrated_engine: Engine) -> None:
    dates = _rows(
        migrated_engine,
        "SELECT kind, at::date::text, source FROM docs.doc_dates WHERE doc_id = 'FIX-CON-001' "
        "ORDER BY 1",
    )
    assert dates == [
        ("created", "2026-01-15", "system"),
        ("deadline", "2026-10-16", "derived"),
        ("effective", "2026-01-15", "system"),
        ("event", "2026-01-15", "system"),
        ("expiry", "2027-01-14", "system"),
        ("renewal", "2027-01-14", "system"),
        ("updated", "2026-01-15", "system"),
    ]
    people = _rows(
        migrated_engine,
        "SELECT person_id, role FROM docs.doc_people WHERE doc_id = 'FIX-CON-001' ORDER BY 2",
    )
    assert people == [
        ("person:fx.olu", "approver"),
        ("person:fx.mira", "owner"),
        ("ext:k.brandt@fixvolt.example", "signatory"),
    ]
    entities = _rows(
        migrated_engine,
        "SELECT entity_id, role, source FROM docs.doc_entities WHERE doc_id = 'FIX-CON-001' "
        "ORDER BY 2",
    )
    assert entities == [
        ("org:fixvolt", "counterparty", "system"),
        ("org:fixvolt", "subject", "derived"),
    ]
    attributes = _rows(
        migrated_engine,
        'SELECT attributes @> \'{"status": "active", "renewal_notice_days": 90}\' '
        "FROM docs.documents WHERE doc_id = 'FIX-CON-001'",
    )
    assert attributes == [(True,)]
    chunk = _rows(
        migrated_engine,
        "SELECT text, section_path FROM docs.chunks WHERE doc_id = 'FIX-CON-001' ORDER BY ord "
        "LIMIT 1",
    )[0]
    assert "Annual fee | 120000 EUR" in chunk[0]
    assert chunk[1] == "FixVolt Maintenance Agreement"


def test_pr_rows(ingested: dict[str, Any], migrated_engine: Engine) -> None:
    doc = _rows(
        migrated_engine,
        "SELECT category, attributes->>'state', attributes->'closes_issues' "
        "FROM docs.documents WHERE doc_id = 'FIX-GHP-001'",
    )
    assert doc == [("knowledge", "merged", [37])]
    dates = _rows(
        migrated_engine,
        "SELECT at::date::text FROM docs.doc_dates WHERE doc_id = 'FIX-GHP-001' "
        "AND kind = 'merged'",
    )
    assert dates == [("2026-02-19",)]
    people = _rows(
        migrated_engine,
        "SELECT person_id, role FROM docs.doc_people WHERE doc_id = 'FIX-GHP-001' ORDER BY 2",
    )
    assert people == [("person:fx.olu", "author"), ("person:fx.tomas", "reviewer")]


def test_links_and_latest_flag(ingested: dict[str, Any], migrated_engine: Engine) -> None:
    links = _rows(
        migrated_engine,
        "SELECT src_doc_id, dst_doc_id, type, source FROM docs.doc_links "
        "WHERE src_doc_id LIKE 'FIX-%' ORDER BY 1, 2, 3",
    )
    assert links == [
        ("FIX-EML-001", "FIX-CON-001", "ATTACHED", "system"),
        ("FIX-EML-001", "FIX-CON-001", "DISCUSSES", "extracted"),
        ("FIX-EML-002", "FIX-EML-001", "IN_THREAD", "system"),
        ("FIX-EML-002", "FIX-EML-001", "REPLY_TO", "system"),
        ("FIX-EML-002", "FIX-MTG-001", "FOLLOWS_UP", "extracted"),
        ("FIX-GHP-001", "FIX-CON-001", "IMPLEMENTS", "extracted"),
        ("FIX-GHP-001", "FIX-GHI-001", "CLOSES", "system"),
        ("FIX-GHP-001", "FIX-GHI-001", "REFERENCES", "extracted"),
        ("FIX-MTG-001", "FIX-CON-001", "DISCUSSES", "extracted"),
        ("FIX-MTG-001", "FIX-MTG-002", "NEXT_IN_SERIES", "derived"),
        ("FIX-SOP-002", "FIX-SOP-001", "SUPERSEDES", "system"),
        ("FIX-TMS-001", "FIX-CON-001", "DISCUSSES", "extracted"),
    ]
    latest = dict(
        _rows(
            migrated_engine,
            "SELECT doc_id, is_latest FROM docs.documents WHERE doc_id LIKE 'FIX-SOP-%'",
        )
    )
    assert latest == {"FIX-SOP-001": False, "FIX-SOP-002": True}


# --- graph -----------------------------------------------------------------------------------


def _edges(store: GraphStore, cypher: str) -> set[tuple[str, ...]]:
    return {tuple(row.values()) for row in store.run(cypher)}


def test_graph_nodes_and_edges(ingested: dict[str, Any]) -> None:
    store = ingested["store"]
    meeting = store.run(
        "MATCH (d:Document:Meeting {doc_id: 'FIX-MTG-001'}) "
        "RETURN d.access_item_ids AS acl, d.category AS category, d.is_latest AS latest"
    )
    assert meeting == [{"acl": ["fx-mtg-renewal"], "category": "collaboration", "latest": True}]
    assert _edges(
        store,
        "MATCH (p:Person)-[r]->(d:Document {doc_id: 'FIX-MTG-001'}) "
        "RETURN p.person_id AS p, type(r) AS t, coalesce(r.attended, true) AS attended",
    ) == {
        ("person:fx.mira", "ORGANIZED", True),
        ("person:fx.tomas", "ATTENDED", True),
        ("person:fx.ines", "INVITED", False),
    }
    assert _edges(
        store,
        "MATCH (d:Email {doc_id: 'FIX-EML-001'})-[r:SENT_TO]->(p:Person) "
        "RETURN p.person_id AS p, r.kind AS kind",
    ) == {("person:fx.tomas", "to"), ("person:fx.ines", "cc")}
    assert _edges(
        store,
        "MATCH (c:Contract {doc_id: 'FIX-CON-001'})-[r:PARTY]->(o:Organization) "
        "RETURN o.entity_id AS o, r.role AS role",
    ) == {("org:fixvolt", "counterparty")}
    assert _edges(
        store,
        "MATCH (pr:PullRequest {doc_id: 'FIX-GHP-001'})-[r]->(d:Document) "
        "RETURN d.doc_id AS d, type(r) AS t",
    ) == {
        ("FIX-GHI-001", "CLOSES"),
        ("FIX-GHI-001", "REFERENCES"),
        ("FIX-CON-001", "IMPLEMENTS"),
    }
    assert _edges(
        store,
        "MATCH (m:Meeting {doc_id: 'FIX-MTG-001'})-[:HAS_ACTION]->(a:ActionItem)"
        "-[:ASSIGNED_TO]->(p:Person) "
        "RETURN a.id AS a, p.person_id AS p, a.access_item_ids[0] AS acl",
    ) == {("FIX-MTG-001:ai:1", "person:fx.tomas", "fx-mtg-renewal")}
    assert _edges(
        store,
        "MATCH (d:Document {doc_id: 'FIX-MTG-001'})-[:DECIDED]->(x:Decision) RETURN x.id AS x",
    ) == {("FIX-MTG-001:dec:1",)}
    assert _edges(
        store,
        "MATCH (d:Document {doc_id: 'FIX-EML-002'})-[:IN_THREAD]->(t:Thread) "
        "RETURN t.thread_id AS t",
    ) == {("fx-thread-renewal",)}
    assert store.run("MATCH (d:Document {doc_id: 'FIX-SOP-001'}) RETURN d.is_latest AS latest") == [
        {"latest": False}
    ]


def test_graph_matches_postgres_for_fixture(ingested: dict[str, Any]) -> None:
    """Drift check scoped to the fixture's keys (the shared dev graph may hold other data)."""
    service, store = ingested["service"], ingested["store"]
    with service._engine.connect() as conn:  # the projection the service would write
        expected = service._full_projection(conn)
    fixture_ids = {
        key
        for rows in expected.nodes.values()
        for key in rows
        if key.startswith(("FIX-", "person:fx.", "ext:k.brandt", "fx-")) or key in FIXTURE_ENTITIES
    }
    for node_key in list(expected.nodes):
        expected.nodes[node_key] = {
            k: v for k, v in expected.nodes[node_key].items() if k in fixture_ids
        }
    for rel_key in list(expected.rels):
        expected.rels[rel_key] = {
            pair: props
            for pair, props in expected.rels[rel_key].items()
            if pair[0] in fixture_ids and pair[1] in fixture_ids
        }
    actual_edges = {
        rel: {pair for pair in pairs if pair[0] in fixture_ids and pair[1] in fixture_ids}
        for rel, pairs in store.edge_sets().items()
    }
    assert diff_projection(expected, expected.label_counts(), actual_edges) == []


def test_second_run_is_idempotent_and_uses_the_cache(ingested: dict[str, Any]) -> None:
    service, llm = ingested["service"], ingested["llm"]
    calls_before = len(llm.calls)
    again = service.run(RAW)
    assert (again.processed, again.skipped_unchanged) == (0, 10)
    forced = service.run(RAW, force=True)
    assert forced.processed == 10
    assert len(llm.calls) == calls_before  # extraction cached by content_hash


def test_registry_lookups(ingested: dict[str, Any]) -> None:
    service = ingested["service"]
    person = service.get_person("person:fx.mira")
    assert person is not None and person.display_name == "Mira Kovac"
    entity = service.get_entity("org:fixvolt")
    assert entity is not None and "FXV" in entity.aliases
    matches = service.search_registry("FXV", kind="entity")
    assert matches[0].id == "org:fixvolt" and matches[0].score >= 0.95
    assert service.search_registry("mira.kovac@avathon.example")[0].id == "person:fx.mira"
