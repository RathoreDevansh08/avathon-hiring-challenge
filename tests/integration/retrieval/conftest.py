"""Retrieval integration fixtures: a tiny ACL-partitioned corpus in Postgres (`docs` schema from
the ingestion migration) and its Neo4j projection, plus a service wired to both.

All seeded rows use the `RTV-` doc-id prefix (and `rtv_test: true` on graph nodes) and are removed
on teardown, so the fixture can share the test database and the Neo4j instance.
"""

from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any
from uuid import UUID, uuid4

import pytest
from neo4j import Driver
from psycopg.types.range import Range
from sqlalchemy import Engine, delete, insert

from knowledge_assistant.identity import AccessContext
from knowledge_assistant.ingestion import RegistryMatch
from knowledge_assistant.platform import FakeEmbedder, FakeReranker, get_neo4j_driver
from knowledge_assistant.retrieval.graph import GraphRunner, GraphTemplates
from knowledge_assistant.retrieval.repository import OutcomeRepository, SearchRepository
from knowledge_assistant.retrieval.schema import (
    action_items,
    chunks,
    decisions,
    doc_dates,
    doc_entities,
    doc_links,
    doc_people,
    doc_topics,
    documents,
    entities,
    people,
    topics,
)
from knowledge_assistant.retrieval.service import RetrievalService
from knowledge_assistant.telemetry import RetrievalEvent

PREFIX = "RTV-"
EMBEDDER = FakeEmbedder(384)


@dataclass
class Doc:
    doc_id: str
    sub_type: str
    category: str
    title: str
    access: list[str]
    team: str
    container: str
    container_kind: str
    text: list[str]
    event_at: datetime
    people: list[tuple[str, str]] = field(default_factory=list)  # (person_id, role)
    topics: list[str] = field(default_factory=list)
    entities: list[tuple[str, str]] = field(default_factory=list)  # (entity_id, role)
    attributes: dict[str, Any] = field(default_factory=dict)
    dates: list[tuple[str, datetime]] = field(default_factory=list)
    speakers: list[list[str]] = field(default_factory=list)  # per chunk
    is_latest: bool = True
    version: str | None = None
    fmt: str = "md"
    source_system: str = "sharepoint"
    sensitivity: str = "internal"
    thread_id: str | None = None
    series_id: str | None = None


def _at(y: int, m: int, d: int) -> datetime:
    return datetime(y, m, d, 9, tzinfo=UTC)


CORPUS: list[Doc] = [
    Doc(
        "RTV-CON-001",
        "contract",
        "enterprise",
        "Voltix master services agreement",
        ["ai-legal"],
        "legal-procurement",
        "sp-legal",
        "sharepoint_folder",
        [
            "Master services agreement with Voltix. Renewal notice period is ninety days.",
            "Pricing schedule and service levels for the Voltix contract.",
        ],
        _at(2025, 6, 1),
        people=[("person:priya.nair", "owner"), ("person:anna.berg", "signatory")],
        topics=["topic:pricing"],
        entities=[("org:voltix", "counterparty")],
        attributes={"contract_type": "msa", "counterparty": "org:voltix", "status": "active"},
        dates=[("effective", _at(2025, 6, 1)), ("expiry", _at(2026, 5, 31))],
        fmt="pdf",
        sensitivity="confidential",
    ),
    Doc(
        "RTV-MTG-001",
        "meeting",
        "collaboration",
        "Voltix renewal sync #3",
        ["ai-legal"],
        "legal-procurement",
        "series-voltix-renewal",
        "meeting_series",
        [
            "Priya: we need to send the renewal notice to Voltix before the deadline.",
            "Rahul: pricing increase of four percent is acceptable for the renewal.",
        ],
        _at(2026, 2, 10),
        people=[
            ("person:priya.nair", "organizer"),
            ("person:rahul.mehta", "attendee"),
            ("person:anna.berg", "absentee"),
        ],
        topics=["topic:pricing"],
        entities=[("org:voltix", "subject")],
        speakers=[["person:priya.nair"], ["person:rahul.mehta"]],
        source_system="teams_meetings",
        series_id="series-voltix-renewal",
    ),
    Doc(
        "RTV-TMS-001",
        "teams_thread",
        "collaboration",
        "Inverter firmware rollout in grid-ops",
        ["ai-ops"],
        "grid-ops",
        "chan-grid-ops",
        "channel",
        [
            "Anna: the inverter firmware update caused an outage at site four.",
            "Omar: rolling back the inverter firmware fixed the outage.",
        ],
        _at(2026, 3, 2),
        people=[("person:anna.berg", "participant"), ("person:omar.haddad", "participant")],
        topics=["topic:outage-handling"],
        entities=[("sys:inverter-firmware", "subject")],
        speakers=[["person:anna.berg"], ["person:omar.haddad"]],
        source_system="teams",
    ),
    Doc(
        "RTV-SOP-001",
        "sop",
        "enterprise",
        "Outage handling SOP v1",
        ["ai-ops"],
        "grid-ops",
        "sp-ops",
        "sharepoint_folder",
        ["Outage handling procedure version one. Escalate to the duty manager."],
        _at(2024, 1, 15),
        people=[("person:omar.haddad", "owner")],
        topics=["topic:outage-handling"],
        attributes={"status": "retired", "process_area": "operations"},
        is_latest=False,
        version="1",
    ),
    Doc(
        "RTV-SOP-002",
        "sop",
        "enterprise",
        "Outage handling SOP v2",
        ["ai-ops"],
        "grid-ops",
        "sp-ops",
        "sharepoint_folder",
        ["Outage handling procedure version two. Escalate to the duty manager and log it."],
        _at(2026, 1, 15),
        people=[("person:omar.haddad", "owner"), ("person:anna.berg", "approver")],
        topics=["topic:outage-handling"],
        attributes={"status": "active", "process_area": "operations"},
        dates=[("review_due", _at(2026, 12, 1))],
        version="2",
    ),
    Doc(
        "RTV-DES-001",
        "design_doc",
        "enterprise",
        "Billing service design",
        ["ai-eng"],
        "platform-eng",
        "space-eng",
        "confluence_space",
        ["Design of the billing service: invoices are generated nightly."],
        _at(2026, 1, 20),
        people=[("person:li.wei", "author")],
        entities=[("proj:atlas", "subject")],
        attributes={"status": "approved"},
        source_system="confluence",
    ),
    Doc(
        "RTV-PRS-001",
        "github_pr",
        "knowledge",
        "Implement nightly invoice job",
        ["ai-eng"],
        "platform-eng",
        "repo-billing",
        "repo",
        ["This PR implements the nightly invoice job from the billing design."],
        _at(2026, 2, 1),
        people=[("person:li.wei", "author"), ("person:rahul.mehta", "reviewer")],
        entities=[("proj:atlas", "subject")],
        attributes={"repo": "billing", "number": 41, "state": "open", "labels": ["billing"]},
        source_system="github",
    ),
    Doc(
        "RTV-EML-001",
        "email_thread",
        "collaboration",
        "Voltix renewal notice draft",
        ["ai-legal"],
        "legal-procurement",
        "mbx-legal",
        "mailbox_group",
        ["Priya: attached is the draft renewal notice for Voltix, please review by Friday."],
        _at(2026, 2, 12),
        people=[("person:priya.nair", "sender"), ("person:rahul.mehta", "recipient")],
        entities=[("org:voltix", "subject")],
        speakers=[["person:priya.nair"]],
        attributes={
            "subject": "Voltix renewal notice",
            "mailbox_group": "mbx-legal",
            "message_count": 2,
        },
        source_system="outlook",
    ),
    # Visible to nobody in the fixture: links through it must never surface.
    Doc(
        "RTV-SEC-001",
        "contract",
        "enterprise",
        "Confidential Voltix side letter",
        ["ai-secret"],
        "legal-procurement",
        "sp-secret",
        "sharepoint_folder",
        ["Side letter granting Voltix an undisclosed discount on outage credits."],
        _at(2026, 3, 1),
        people=[("person:priya.nair", "owner")],
        topics=["topic:outage-handling"],
        entities=[("org:voltix", "counterparty")],
        attributes={"contract_type": "nda", "counterparty": "org:voltix", "status": "active"},
        sensitivity="restricted",
    ),
]

LINKS = [  # (src, dst, type)
    ("RTV-MTG-001", "RTV-CON-001", "DISCUSSES"),
    ("RTV-SOP-002", "RTV-SOP-001", "SUPERSEDES"),
    ("RTV-PRS-001", "RTV-DES-001", "IMPLEMENTS"),
    ("RTV-TMS-001", "RTV-SEC-001", "REFERENCES"),
    ("RTV-SEC-001", "RTV-SOP-002", "REFERENCES"),
]

PEOPLE = {
    "person:priya.nair": "Priya Nair",
    "person:rahul.mehta": "Rahul Mehta",
    "person:anna.berg": "Anna Berg",
    "person:omar.haddad": "Omar Haddad",
    "person:li.wei": "Li Wei",
}
ENTITIES = {
    "org:voltix": ("org", "Voltix", "Organization"),
    "sys:inverter-firmware": ("system", "Inverter firmware", "System"),
    "proj:atlas": ("project", "Atlas", "Project"),
}
TOPICS = {"topic:pricing": "Pricing", "topic:outage-handling": "Outage handling"}

ACTION_ITEMS = [  # (id, doc, text, owner, due, status)
    (
        "RTV-AI-1",
        "RTV-MTG-001",
        "Send the renewal notice to Voltix",
        "person:priya.nair",
        date(2026, 2, 20),
        "open",
    ),
    (
        "RTV-AI-2",
        "RTV-SEC-001",
        "Approve the side letter",
        "person:priya.nair",
        date(2026, 3, 5),
        "open",
    ),
]
DECISIONS = [  # (id, doc, text, by, at)
    (
        "RTV-DEC-1",
        "RTV-MTG-001",
        "Accept a four percent price increase",
        "person:rahul.mehta",
        _at(2026, 2, 10),
    ),
    (
        "RTV-DEC-2",
        "RTV-SEC-001",
        "Grant the undisclosed discount",
        "person:priya.nair",
        _at(2026, 3, 1),
    ),
]
OUTCOME_ENTITY = {"RTV-MTG-001": "org:voltix", "RTV-SEC-001": "org:voltix"}


def _ctx(username: str, items: set[str], teams: set[str]) -> AccessContext:
    return AccessContext(
        user_id=uuid4(),
        username=username,
        person_id=f"person:{username}",
        display_name=username,
        team_ids=frozenset(teams),
        access_item_ids=frozenset(items),
    )


USERS: dict[str, AccessContext] = {
    "priya.nair": _ctx("priya.nair", {"ai-legal"}, {"legal-procurement"}),
    "anna.berg": _ctx("anna.berg", {"ai-ops"}, {"grid-ops"}),
    "li.wei": _ctx("li.wei", {"ai-eng", "ai-ops"}, {"platform-eng"}),
    "rahul.mehta": _ctx("rahul.mehta", {"ai-legal", "ai-eng"}, {"legal-procurement"}),
    "nobody": _ctx("nobody", set(), set()),
}


def visible_ids(ctx: AccessContext) -> set[str]:
    return {d.doc_id for d in CORPUS if set(d.access) & ctx.access_item_ids}


ALL_IDS = {d.doc_id for d in CORPUS}


def _cleanup_pg(engine: Engine) -> None:
    ids = sorted(ALL_IDS)
    with engine.begin() as conn:
        conn.execute(delete(action_items).where(action_items.c.doc_id.in_(ids)))
        conn.execute(delete(decisions).where(decisions.c.doc_id.in_(ids)))
        conn.execute(delete(chunks).where(chunks.c.doc_id.in_(ids)))
        conn.execute(delete(doc_people).where(doc_people.c.doc_id.in_(ids)))
        conn.execute(delete(doc_entities).where(doc_entities.c.doc_id.in_(ids)))
        conn.execute(delete(doc_topics).where(doc_topics.c.doc_id.in_(ids)))
        conn.execute(delete(doc_dates).where(doc_dates.c.doc_id.in_(ids)))
        conn.execute(delete(doc_links).where(doc_links.c.src_doc_id.in_(ids)))
        conn.execute(delete(documents).where(documents.c.doc_id.in_(ids)))
        conn.execute(delete(people).where(people.c.person_id.in_(sorted(PEOPLE))))
        conn.execute(delete(entities).where(entities.c.entity_id.in_(sorted(ENTITIES))))
        conn.execute(delete(topics).where(topics.c.topic_id.in_(sorted(TOPICS))))


def _seed_pg(engine: Engine) -> None:
    now = datetime.now(UTC)
    with engine.begin() as conn:
        for pid, name in PEOPLE.items():
            conn.execute(
                insert(people).values(
                    person_id=pid, username=pid.split(":", 1)[1], display_name=name,
                    email=None, aliases=[name.split()[0]], is_external=False,
                    org_id=None, team_id=None,
                )
            )  # fmt: skip
        for eid, (etype, name, _label) in ENTITIES.items():
            conn.execute(
                insert(entities).values(
                    entity_id=eid, type=etype, name=name, aliases=[], provisional=False
                )
            )
        for tid, label in TOPICS.items():
            conn.execute(insert(topics).values(topic_id=tid, label=label, aliases=[]))
        for d in CORPUS:
            conn.execute(
                insert(documents).values(
                    doc_id=d.doc_id, sub_type=d.sub_type, category=d.category, title=d.title,
                    source_system=d.source_system, source_url=f"https://example/{d.doc_id}",
                    format=d.fmt, language="en", container_kind=d.container_kind,
                    container_id=d.container, owning_team=d.team, sensitivity=d.sensitivity,
                    created_at=d.event_at, updated_at=d.event_at, event_at=d.event_at,
                    version=d.version, is_latest=d.is_latest, thread_id=d.thread_id,
                    series_id=d.series_id, parent_id=None, access_item_ids=d.access,
                    person_ids=sorted({p for p, _ in d.people}), topic_ids=d.topics,
                    entity_ids=[e for e, _ in d.entities], attributes=d.attributes,
                    summary_1line=d.title, content_hash=d.doc_id, owner_user_id=None,
                    session_id=None, ingested_at=now,
                )
            )  # fmt: skip
            offset = 0
            for i, text_value in enumerate(d.text):
                conn.execute(
                    insert(chunks).values(
                        chunk_id=f"{d.doc_id}#{i}", doc_id=d.doc_id, ord=i, text=text_value,
                        section_path="", char_start=offset,
                        char_end=offset + len(text_value),
                        speakers=d.speakers[i] if i < len(d.speakers) else [],
                        event_at=d.event_at,
                        embedding=EMBEDDER.embed([text_value], kind="passage")[0],
                    )
                )  # fmt: skip
                offset += len(text_value) + 1
            for pid, role in d.people:
                conn.execute(
                    insert(doc_people).values(
                        doc_id=d.doc_id, person_id=pid, role=role, attrs={}, source="system"
                    )
                )
            for tid in d.topics:
                conn.execute(
                    insert(doc_topics).values(
                        doc_id=d.doc_id, topic_id=tid, source="extracted", confidence=0.9
                    )
                )
            for eid, role in d.entities:
                conn.execute(
                    insert(doc_entities).values(
                        doc_id=d.doc_id, entity_id=eid, role=role, source="system",
                        confidence=1.0,
                    )
                )  # fmt: skip
            for kind, at in [("event", d.event_at), *d.dates]:
                conn.execute(
                    insert(doc_dates).values(doc_id=d.doc_id, kind=kind, at=at, source="system")
                )
        for src, dst, ltype in LINKS:
            conn.execute(
                insert(doc_links).values(
                    src_doc_id=src, dst_doc_id=dst, type=ltype, source="system",
                    confidence=1.0, evidence="",
                )
            )  # fmt: skip
        for aid, doc_id, text_value, owner, due, status in ACTION_ITEMS:
            conn.execute(
                insert(action_items).values(
                    id=aid, doc_id=doc_id, text=text_value, owner_person_id=owner, due=due,
                    status=status, span=Range(0, len(text_value), bounds="[)"),
                )
            )  # fmt: skip
        for did, doc_id, text_value, by, at in DECISIONS:
            conn.execute(
                insert(decisions).values(
                    id=did, doc_id=doc_id, text=text_value, decided_by_person_id=by,
                    decided_at=at, span=Range(0, len(text_value), bounds="[)"),
                )
            )  # fmt: skip


ROLE_REL = {
    "sender": "SENT",
    "recipient": "SENT_TO",
    "owner": "OWNS",
    "signatory": "SIGNED",
    "organizer": "ORGANIZED",
    "attendee": "ATTENDED",
    "absentee": "INVITED",
    "participant": "POSTED_IN",
    "approver": "APPROVED",
    "author": "AUTHORED",
    "reviewer": "REVIEWED",
}

_CLEAN_GRAPH = "MATCH (n) WHERE n.rtv_test = true DETACH DELETE n"

# Test-only seeding Cypher: labels and relationship types come from the constant tables above.
_CREATE_ENTITY = {
    label: f"CREATE (:{label} {{entity_id: $id, name: $name, rtv_test: true}})"
    for label in ("Organization", "System", "Project")
}
_CREATE_PERSON_REL = {
    rel: "MATCH (p:Person {person_id: $pid}), (doc:Document {doc_id: $id}) "
    f"CREATE (p)-[:{rel}]->(doc)"
    for rel in ROLE_REL.values()
}
# DATA-MODEL §7: (Email)-[:SENT_TO {kind}]->(Person) points from the doc to the person.
_CREATE_PERSON_REL["SENT_TO"] = (
    "MATCH (p:Person {person_id: $pid}), (doc:Document {doc_id: $id}) "
    "CREATE (doc)-[:SENT_TO {kind: 'to'}]->(p)"
)
_CREATE_PERSON_REL["INVITED"] = (
    "MATCH (p:Person {person_id: $pid}), (doc:Document {doc_id: $id}) "
    "CREATE (p)-[:INVITED {attended: false}]->(doc)"
)
_CREATE_ENTITY_REL = {
    (label, rel): f"MATCH (doc:Document {{doc_id: $id}}), (e:{label} {{entity_id: $eid}}) "
    f"CREATE (doc)-[:{rel} {{role: $role, confidence: 1.0}}]->(e)"
    for label in ("Organization", "System", "Project")
    for rel in ("PARTY", "ABOUT")
}
_CREATE_LINK = {
    t: "MATCH (a:Document {doc_id: $src}), (b:Document {doc_id: $dst}) "
    f"CREATE (a)-[:{t} {{source: 'system', confidence: 1.0}}]->(b)"
    for t in ("DISCUSSES", "SUPERSEDES", "IMPLEMENTS", "REFERENCES")
}


def _seed_graph(driver: Driver) -> None:
    with driver.session() as s:
        s.run(_CLEAN_GRAPH).consume()
        for pid, name in PEOPLE.items():
            s.run(
                "CREATE (:Person {person_id: $id, display_name: $name, rtv_test: true})",
                id=pid,
                name=name,
            ).consume()
        for eid, (_t, name, label) in ENTITIES.items():
            s.run(_CREATE_ENTITY[label], id=eid, name=name).consume()
        for tid, label in TOPICS.items():
            degree = sum(1 for d in CORPUS if tid in d.topics)
            s.run(
                "CREATE (:Topic {topic_id: $id, label: $label, degree: $degree, rtv_test: true})",
                id=tid,
                label=label,
                degree=degree,
            ).consume()
        for d in CORPUS:
            s.run(
                "CREATE (doc:Document {doc_id: $id, title: $title, sub_type: $sub_type, "
                "category: $category, event_at: $event_at, is_latest: $is_latest, "
                "version: $version, access_item_ids: $acl, rtv_test: true}) "
                "MERGE (c:Container {container_id: $container}) "
                "ON CREATE SET c.kind = $kind, c.name = $container, c.rtv_test = true "
                "CREATE (doc)-[:IN]->(c)",
                id=d.doc_id,
                title=d.title,
                sub_type=d.sub_type,
                category=d.category,
                event_at=d.event_at,
                is_latest=d.is_latest,
                version=d.version,
                acl=d.access,
                container=d.container,
                kind=d.container_kind,
            ).consume()
            for pid, role in d.people:
                s.run(_CREATE_PERSON_REL[ROLE_REL[role]], pid=pid, id=d.doc_id).consume()
            for tid in d.topics:
                s.run(
                    "MATCH (doc:Document {doc_id: $id}), (t:Topic {topic_id: $tid}) "
                    "CREATE (doc)-[:HAS_TOPIC {confidence: 0.9}]->(t)",
                    id=d.doc_id,
                    tid=tid,
                ).consume()
            for eid, role in d.entities:
                rel = "PARTY" if role == "counterparty" else "ABOUT"
                query = _CREATE_ENTITY_REL[(ENTITIES[eid][2], rel)]
                s.run(query, id=d.doc_id, eid=eid, role=role).consume()
        for src, dst, ltype in LINKS:
            s.run(_CREATE_LINK[ltype], src=src, dst=dst).consume()
        # A generic topic over the supernode threshold, shared by two otherwise unrelated docs.
        s.run(
            "CREATE (t:Topic {topic_id: 'topic:rtv-update', label: 'update', degree: 60, "
            "rtv_test: true}) WITH t "
            "MATCH (d:Document) WHERE d.doc_id IN ['RTV-DES-001', 'RTV-CON-001'] "
            "CREATE (d)-[:HAS_TOPIC {confidence: 0.5}]->(t)"
        ).consume()
        s.run(
            "MATCH (a:Document {doc_id: 'RTV-MTG-001'}) CREATE (a)-[:IN_THREAD]->"
            "(:Thread {thread_id: 'RTV-thread-1', rtv_test: true})"
        ).consume()
        for aid, doc_id, text_value, owner, due, status in ACTION_ITEMS:
            s.run(
                "MATCH (doc:Document {doc_id: $doc}), (p:Person {person_id: $owner}), "
                "(e:Organization {entity_id: $eid}) "
                "CREATE (doc)-[:HAS_ACTION]->(x:ActionItem {id: $id, text: $text, due: $due, "
                "status: $status, access_item_ids: doc.access_item_ids, rtv_test: true}) "
                "CREATE (x)-[:ASSIGNED_TO]->(p) CREATE (x)-[:ABOUT]->(e)",
                doc=doc_id,
                owner=owner,
                id=aid,
                text=text_value,
                due=due,
                status=status,
                eid=OUTCOME_ENTITY[doc_id],
            ).consume()
        for did, doc_id, text_value, _by, at in DECISIONS:
            s.run(
                "MATCH (doc:Document {doc_id: $doc}), (e:Organization {entity_id: $eid}) "
                "CREATE (doc)-[:DECIDED]->(x:Decision {id: $id, text: $text, decided_at: $at, "
                "access_item_ids: doc.access_item_ids, rtv_test: true}) "
                "CREATE (x)-[:ABOUT]->(e)",
                doc=doc_id,
                id=did,
                text=text_value,
                at=at,
                eid=OUTCOME_ENTITY[doc_id],
            ).consume()


REGISTRY: dict[str, RegistryMatch] = {
    "Voltix": RegistryMatch(id="org:voltix", kind="entity", type="org", label="Voltix", score=1.0),
    "Rahul": RegistryMatch(id="person:rahul.mehta", kind="person", label="Rahul Mehta", score=0.95),
    "Anna": RegistryMatch(id="person:anna.berg", kind="person", label="Anna Berg", score=0.95),
    "Atlas": RegistryMatch(
        id="proj:atlas", kind="entity", type="project", label="Atlas", score=0.9
    ),
    "grid-ops": RegistryMatch(
        id="chan-grid-ops", kind="container", type="channel", label="#grid-ops", score=1.0
    ),
    "RTV-SEC-001": RegistryMatch(
        id="RTV-SEC-001", kind="document", label="Confidential Voltix side letter", score=1.0
    ),
}


def fake_registry(name: str, *, kind: str | None = None, limit: int = 5) -> list[RegistryMatch]:
    match = REGISTRY.get(name)
    return [match] if match else []


@pytest.fixture(scope="session")
def neo4j_driver() -> Driver:
    return get_neo4j_driver()


@pytest.fixture(scope="session")
def corpus(migrated_engine: Engine, neo4j_driver: Driver) -> Iterator[None]:
    _cleanup_pg(migrated_engine)
    _seed_pg(migrated_engine)
    _seed_graph(neo4j_driver)
    yield
    _cleanup_pg(migrated_engine)
    with neo4j_driver.session() as s:
        s.run(_CLEAN_GRAPH).consume()


@pytest.fixture
def events() -> list[RetrievalEvent]:
    return []


@pytest.fixture
def service(
    corpus: None, migrated_engine: Engine, neo4j_driver: Driver, events: list[RetrievalEvent]
) -> RetrievalService:
    return RetrievalService(
        SearchRepository(migrated_engine),
        GraphTemplates(GraphRunner(neo4j_driver).run),
        EMBEDDER,
        reranker=FakeReranker(),
        outcomes=OutcomeRepository(migrated_engine),
        record=events.append,
        trace_id=lambda: UUID(int=0),
        registry_search=fake_registry,
    )


@dataclass(frozen=True)
class World:
    """Fixture data for test modules (sibling imports don't work with importlib mode)."""

    corpus: list[Doc]
    users: dict[str, AccessContext]
    people: dict[str, str]
    entities: dict[str, tuple[str, str, str]]

    def visible(self, ctx: AccessContext) -> set[str]:
        return visible_ids(ctx)


@pytest.fixture(scope="session")
def world() -> World:
    return World(CORPUS, USERS, PEOPLE, ENTITIES)
