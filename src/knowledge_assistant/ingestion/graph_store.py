"""Neo4j projection of the `docs` schema (DATA-MODEL Ã‚Â§7) and its drift check (Ã‚Â§10).

Everything written here is computed from Postgres rows by the pure `build_*` functions, so the
graph can always be rebuilt (`graph_sync`) and verified against PG. Writes are `MERGE`-based
`UNWIND` batches of 1000. Labels and relationship types come only from the fixed maps below
(never from user input), which is why the Cypher text is assembled from them.
"""

import hashlib
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from neo4j import Driver

from knowledge_assistant.ingestion.resolve import RegistryKind
from knowledge_assistant.sample_data import EntityType, LinkType, Provenance, Role, SubType

BATCH_SIZE = 1000

DOC_LABEL: dict[SubType, str] = {
    SubType.EMAIL_THREAD: "Email",
    SubType.TEAMS_THREAD: "TeamsThread",
    SubType.MEETING: "Meeting",
    SubType.CONTRACT: "Contract",
    SubType.SOP: "SOP",
    SubType.REPORT: "Report",
    SubType.DESIGN_DOC: "DesignDoc",
    SubType.GITHUB_README: "Readme",
    SubType.GITHUB_ISSUE: "Issue",
    SubType.GITHUB_PR: "PullRequest",
    SubType.SHAREPOINT_DOC: "SharePointDoc",
    SubType.CONFLUENCE_PAGE: "ConfluencePage",
}
ENTITY_LABEL: dict[str, str] = {
    EntityType.PROJECT.value: "Project",
    EntityType.ORG.value: "Organization",
    EntityType.SYSTEM.value: "System",
    EntityType.COMPONENT.value: "Component",
    EntityType.PRODUCT.value: "Product",
    EntityType.LOCATION.value: "Location",
}
CONTAINER_LABEL: dict[str, str] = {
    "channel": "Channel",
    "mailbox_group": "Mailbox",
    "meeting_series": "MeetingSeries",
    "repo": "Repository",
    "sharepoint_folder": "Folder",
    "confluence_space": "Space",
}

# (relationship type, direction) per role; "out" = Person -> Document.
_ROLE_REL: dict[str, tuple[str, str]] = {
    Role.AUTHOR.value: ("AUTHORED", "out"),
    Role.CONTRIBUTOR.value: ("CONTRIBUTED", "out"),
    Role.LAST_EDITOR.value: ("EDITED", "out"),
    Role.SENDER.value: ("SENT", "out"),
    Role.RECIPIENT.value: ("SENT_TO", "in"),
    Role.CC.value: ("SENT_TO", "in"),
    Role.ORGANIZER.value: ("ORGANIZED", "out"),
    Role.ATTENDEE.value: ("ATTENDED", "out"),
    Role.ABSENTEE.value: ("INVITED", "out"),
    Role.PRESENTER.value: ("PRESENTED", "out"),
    Role.PARTICIPANT.value: ("POSTED_IN", "out"),
    Role.REVIEWER.value: ("REVIEWED", "out"),
    Role.APPROVER.value: ("APPROVED", "out"),
    Role.SIGNATORY.value: ("SIGNED", "out"),
    Role.OWNER.value: ("OWNS", "out"),
    Role.ASSIGNEE.value: ("ASSIGNED", "out"),
    Role.MENTIONED.value: ("MENTIONS_PERSON", "in"),
}
PERSON_DOC_TYPES = tuple(sorted({rel for rel, _ in _ROLE_REL.values()}))
LINK_TYPES = tuple(t.value for t in LinkType)
OUTCOME_ABOUT_TYPES = {EntityType.PROJECT.value, EntityType.SYSTEM.value, EntityType.ORG.value}

# Every label / relationship the verifier counts.
CHECKED_LABELS = (
    "Document",
    *DOC_LABEL.values(),
    "Person",
    "Team",
    "Entity",
    *ENTITY_LABEL.values(),
    "Topic",
    "Container",
    "Thread",
    "ActionItem",
    "Decision",
)
CHECKED_REL_TYPES = tuple(
    sorted(
        {
            *PERSON_DOC_TYPES,
            *LINK_TYPES,
            "MEMBER_OF",
            "WORKS_FOR",
            "WORKS_ON",
            "ABOUT",
            "PARTY",
            "MENTIONS_ORG",
            "HAS_TOPIC",
            "IN",
            "OWNED_BY",
            "IN_THREAD",
            "VISIBLE_VIA",
            "DECIDED",
            "HAS_ACTION",
            "ASSIGNED_TO",
        }
    )
)
_ANY_KEY = (
    "coalesce({v}.doc_id, {v}.person_id, {v}.entity_id, {v}.topic_id, {v}.team_id, "
    "{v}.container_id, {v}.thread_id, {v}.id)"
)

SCHEMA_STATEMENTS: tuple[str, ...] = (
    *(
        f"CREATE CONSTRAINT {label.lower()}_key IF NOT EXISTS "
        f"FOR (n:{label}) REQUIRE n.{key} IS UNIQUE"
        for label, key in (
            ("Document", "doc_id"),
            ("Person", "person_id"),
            ("Team", "team_id"),
            ("Entity", "entity_id"),
            *((label, "entity_id") for label in ENTITY_LABEL.values()),
            ("Topic", "topic_id"),
            ("Container", "container_id"),
            ("Thread", "thread_id"),
            ("ActionItem", "id"),
            ("Decision", "id"),
        )
    ),
    "CREATE INDEX document_event_at IF NOT EXISTS FOR (n:Document) ON (n.event_at)",
    "CREATE INDEX document_sub_type IF NOT EXISTS FOR (n:Document) ON (n.sub_type)",
    "CREATE INDEX action_item_due IF NOT EXISTS FOR (n:ActionItem) ON (n.due)",
    "CREATE FULLTEXT INDEX docTitles IF NOT EXISTS FOR (n:Document) ON EACH [n.title]",
    "CREATE FULLTEXT INDEX names IF NOT EXISTS "
    "FOR (n:Person|Organization|Project|System|Component|Product|Location|Topic) "
    "ON EACH [n.display_name, n.name, n.label, n.aliases_text]",
)


# --- projection model ------------------------------------------------------------------------


@dataclass(frozen=True)
class NodeKey:
    label: str  # MERGE label (has the uniqueness constraint)
    key: str  # key property
    extra_labels: tuple[str, ...] = ()


@dataclass(frozen=True)
class RelKey:
    type: str
    src: tuple[str, str]  # (label, key property)
    dst: tuple[str, str]


@dataclass
class Projection:
    nodes: dict[NodeKey, dict[str, dict[str, Any]]] = field(default_factory=dict)
    rels: dict[RelKey, dict[tuple[str, str], dict[str, Any]]] = field(default_factory=dict)

    def node(self, key: NodeKey, id_: str, props: Mapping[str, Any]) -> None:
        existing = self.nodes.setdefault(key, {}).get(id_)
        merged = {**(existing or {}), **{k: v for k, v in props.items() if v is not None}}
        self.nodes[key][id_] = merged

    def rel(self, key: RelKey, src: str, dst: str, props: Mapping[str, Any] | None = None) -> None:
        self.rels.setdefault(key, {}).setdefault((src, dst), dict(props or {}))

    def merge(self, other: "Projection") -> None:
        for node_key, rows in other.nodes.items():
            for id_, props in rows.items():
                self.node(node_key, id_, props)
        for rel_key, edges in other.rels.items():
            for (src, dst), props in edges.items():
                self.rel(rel_key, src, dst, props)

    def label_counts(self) -> dict[str, int]:
        ids: dict[str, set[str]] = {}
        for node_key, rows in self.nodes.items():
            for label in (node_key.label, *node_key.extra_labels):
                ids.setdefault(label, set()).update(rows)
        return {label: len(values) for label, values in ids.items()}

    def edge_sets(self) -> dict[str, set[tuple[str, str]]]:
        edges: dict[str, set[tuple[str, str]]] = {}
        for rel_key, rows in self.rels.items():
            edges.setdefault(rel_key.type, set()).update(rows)
        return edges


_DOC = ("Document", "doc_id")
_PERSON = ("Person", "person_id")
_ENTITY = ("Entity", "entity_id")
_TEAM = ("Team", "team_id")
_TOPIC = ("Topic", "topic_id")
_CONTAINER = ("Container", "container_id")
_THREAD = ("Thread", "thread_id")
_ACTION = ("ActionItem", "id")
_DECISION = ("Decision", "id")


def _aliases_text(aliases: Iterable[str]) -> str:
    return " | ".join(aliases)


def build_registry(
    people: Sequence[Mapping[str, Any]],
    entities: Sequence[Mapping[str, Any]],
    topics: Sequence[Mapping[str, Any]],
    topic_degree: Mapping[str, int] | None = None,
) -> Projection:
    p = Projection()
    for person in people:
        aliases = list(person.get("aliases") or [])
        p.node(
            NodeKey(*_PERSON),
            person["person_id"],
            {
                "person_id": person["person_id"],
                "display_name": person["display_name"],
                "email": person.get("email"),
                "aliases": aliases,
                "aliases_text": _aliases_text(aliases),
                "is_external": bool(person.get("is_external")),
            },
        )
        if person.get("team_id"):
            p.node(NodeKey(*_TEAM), person["team_id"], {"team_id": person["team_id"]})
            p.rel(RelKey("MEMBER_OF", _PERSON, _TEAM), person["person_id"], person["team_id"])
    entity_ids = {e["entity_id"] for e in entities}
    for entity in entities:
        aliases = list(entity.get("aliases") or [])
        label = ENTITY_LABEL.get(entity["type"])
        p.node(
            NodeKey("Entity", "entity_id", (label,) if label else ()),
            entity["entity_id"],
            {
                "entity_id": entity["entity_id"],
                "type": entity["type"],
                "name": entity["name"],
                "aliases": aliases,
                "aliases_text": _aliases_text(aliases),
                "provisional": bool(entity.get("provisional")),
            },
        )
    for person in people:
        org_id = person.get("org_id")
        if person.get("is_external") and isinstance(org_id, str) and org_id in entity_ids:
            p.rel(RelKey("WORKS_FOR", _PERSON, _ENTITY), person["person_id"], org_id)
    degree = topic_degree or {}
    for topic in topics:
        aliases = list(topic.get("aliases") or [])
        p.node(
            NodeKey(*_TOPIC),
            topic["topic_id"],
            {
                "topic_id": topic["topic_id"],
                "label": topic["label"],
                "aliases": aliases,
                "aliases_text": _aliases_text(aliases),
                "degree": int(degree.get(topic["topic_id"], 0)),
            },
        )
    return p


def build_documents(
    rows: Mapping[str, Sequence[Mapping[str, Any]]],
    entity_aliases: Mapping[str, Sequence[str]],
) -> Projection:
    """Nodes and edges owned by the given documents (incl. their outgoing doc links).

    `rows` holds the PG rows for those docs: documents, doc_people, doc_entities, doc_topics,
    action_items, decisions, doc_links; plus `containers` (container_id -> kind) for the whole
    corpus. `entity_aliases` maps entity_id -> type + names, used for outcome ABOUT edges.
    """
    p = Projection()
    docs = {d["doc_id"]: d for d in rows["documents"]}
    container_kinds: dict[str, str] = {
        str(c["container_id"]): str(c["container_kind"]) for c in rows.get("containers", [])
    }
    for doc in docs.values():
        _document_node(p, doc, container_kinds)
    _people_edges(p, rows.get("doc_people", []), docs)
    entity_types = {e: names[0] for e, names in entity_aliases.items() if names}
    for row in rows.get("doc_entities", []):
        _entity_edge(p, row, entity_types.get(row["entity_id"]))
    for row in rows.get("doc_topics", []):
        p.rel(
            RelKey("HAS_TOPIC", _DOC, _TOPIC),
            row["doc_id"],
            row["topic_id"],
            {"confidence": float(row["confidence"]), "source": row["source"]},
        )
    _outcomes(p, rows, docs, entity_aliases)
    for link in rows.get("doc_links", []):
        if link["src_doc_id"] in docs:
            p.rel(
                RelKey(link["type"], _DOC, _DOC),
                link["src_doc_id"],
                link["dst_doc_id"],
                {"source": link["source"], "confidence": float(link["confidence"])},
            )
    return p


def _document_node(
    p: Projection, doc: Mapping[str, Any], container_kinds: Mapping[str, str]
) -> None:
    doc_id = doc["doc_id"]
    attributes = doc.get("attributes") or {}
    access = list(doc.get("access_item_ids") or [])
    p.node(
        NodeKey("Document", "doc_id", (DOC_LABEL[SubType(doc["sub_type"])],)),
        doc_id,
        {
            "doc_id": doc_id,
            "title": doc["title"],
            "category": doc["category"],
            "sub_type": doc["sub_type"],
            "event_at": doc["event_at"],
            "is_latest": bool(doc.get("is_latest", True)),
            "status": attributes.get("status") or attributes.get("state"),
            "access_item_ids": access,
            "source_url": doc.get("source_url"),
            "owning_team": doc.get("owning_team"),
            "session_id": str(doc["session_id"]) if doc.get("session_id") else None,
        },
    )
    _container(p, doc["container_id"], doc["container_kind"])
    p.rel(RelKey("IN", _DOC, _CONTAINER), doc_id, doc["container_id"])
    for access_id in access:
        _container(p, access_id, container_kinds.get(access_id))
        p.rel(RelKey("VISIBLE_VIA", _DOC, _CONTAINER), doc_id, access_id)
    team = doc.get("owning_team")
    if team:
        p.node(NodeKey(*_TEAM), team, {"team_id": team})
        p.rel(RelKey("OWNED_BY", _DOC, _TEAM), doc_id, team)
        p.rel(RelKey("OWNED_BY", _CONTAINER, _TEAM), doc["container_id"], team)
    if doc.get("thread_id"):
        p.node(NodeKey(*_THREAD), doc["thread_id"], {"thread_id": doc["thread_id"]})
        p.rel(RelKey("IN_THREAD", _DOC, _THREAD), doc_id, doc["thread_id"])


def _container(p: Projection, container_id: str, kind: str | None) -> None:
    label = CONTAINER_LABEL.get(kind or "")
    p.node(
        NodeKey("Container", "container_id", (label,) if label else ()),
        container_id,
        {"container_id": container_id, "kind": kind or "access_item", "name": container_id},
    )


def _people_edges(
    p: Projection, rows: Iterable[Mapping[str, Any]], docs: Mapping[str, Mapping[str, Any]]
) -> None:
    for row in rows:
        role = row["role"]
        attrs = row.get("attrs") or {}
        rel_type, direction = _ROLE_REL[role]
        props: dict[str, Any] = {"source": row["source"]}
        if role == Role.ATTENDEE.value and attrs.get("attended") is False:
            rel_type = "INVITED"
        if rel_type == "INVITED":
            props["attended"] = False
        if role in {Role.RECIPIENT.value, Role.CC.value}:
            props["kind"] = "to" if role == Role.RECIPIENT.value else "cc"
        if "required" in attrs:
            props["required"] = bool(attrs["required"])
        if rel_type == "POSTED_IN" and attrs.get("message_count") is not None:
            props["message_count"] = attrs["message_count"]
        if rel_type == "MENTIONS_PERSON":
            props["confidence"] = 1.0 if row["source"] == Provenance.SYSTEM.value else 0.8
        if direction == "out":
            p.rel(RelKey(rel_type, _PERSON, _DOC), row["person_id"], row["doc_id"], props)
        else:
            p.rel(RelKey(rel_type, _DOC, _PERSON), row["doc_id"], row["person_id"], props)


_ENTITY_ROLE_PRIORITY = {"counterparty": 0, "party": 1, "subject": 2, "mentioned": 3}


def _entity_edge(p: Projection, row: Mapping[str, Any], entity_type: str | None) -> None:
    props = {"role": row["role"], "confidence": float(row["confidence"]), "source": row["source"]}
    if entity_type == EntityType.ORG.value:
        if row["role"] in {"counterparty", "party"}:
            props = {**props, "role": "counterparty" if row["role"] == "counterparty" else "party"}
            _rel_best(p, RelKey("PARTY", _DOC, _ENTITY), row["doc_id"], row["entity_id"], props)
        else:
            _rel_best(
                p, RelKey("MENTIONS_ORG", _DOC, _ENTITY), row["doc_id"], row["entity_id"], props
            )
        return
    _rel_best(p, RelKey("ABOUT", _DOC, _ENTITY), row["doc_id"], row["entity_id"], props)


def _rel_best(p: Projection, key: RelKey, src: str, dst: str, props: dict[str, Any]) -> None:
    """One edge per (type, src, dst); a stronger role (subject over mentioned) wins."""
    edges = p.rels.setdefault(key, {})
    current = edges.get((src, dst))
    rank = _ENTITY_ROLE_PRIORITY.get(str(props.get("role")), 9)
    if current is None or rank < _ENTITY_ROLE_PRIORITY.get(str(current.get("role")), 9):
        edges[(src, dst)] = props


def _outcomes(
    p: Projection,
    rows: Mapping[str, Sequence[Mapping[str, Any]]],
    docs: Mapping[str, Mapping[str, Any]],
    entity_aliases: Mapping[str, Sequence[str]],
) -> None:
    for item in rows.get("action_items", []):
        doc = docs[item["doc_id"]]
        p.node(
            NodeKey(*_ACTION),
            item["id"],
            {
                "id": item["id"],
                "text": item["text"],
                "status": item["status"],
                "due": item.get("due"),
                "access_item_ids": list(doc.get("access_item_ids") or []),
                "source_doc_id": item["doc_id"],
            },
        )
        p.rel(RelKey("HAS_ACTION", _DOC, _ACTION), item["doc_id"], item["id"])
        if item.get("owner_person_id"):
            p.rel(RelKey("ASSIGNED_TO", _ACTION, _PERSON), item["id"], item["owner_person_id"])
        for entity_id in outcome_entities(item["text"], doc, entity_aliases):
            p.rel(RelKey("ABOUT", _ACTION, _ENTITY), item["id"], entity_id)
    for decision in rows.get("decisions", []):
        doc = docs[decision["doc_id"]]
        p.node(
            NodeKey(*_DECISION),
            decision["id"],
            {
                "id": decision["id"],
                "text": decision["text"],
                "decided_at": decision.get("decided_at"),
                "decided_by": decision.get("decided_by_person_id"),
                "access_item_ids": list(doc.get("access_item_ids") or []),
                "source_doc_id": decision["doc_id"],
            },
        )
        p.rel(RelKey("DECIDED", _DOC, _DECISION), decision["doc_id"], decision["id"])
        for entity_id in outcome_entities(decision["text"], doc, entity_aliases):
            p.rel(RelKey("ABOUT", _DECISION, _ENTITY), decision["id"], entity_id)


def outcome_entities(
    text: str, doc: Mapping[str, Any], entity_aliases: Mapping[str, Sequence[str]]
) -> list[str]:
    """Project / system / org entities of the doc whose name or alias occurs in the item text.

    `entity_aliases[entity_id]` = [type, name, *aliases].
    """
    lowered = f" {text.lower()} "
    found = []
    for entity_id in doc.get("entity_ids") or []:
        info = entity_aliases.get(entity_id)
        if not info or info[0] not in OUTCOME_ABOUT_TYPES:
            continue
        if any(len(name) >= 3 and name.lower() in lowered for name in info[1:]):
            found.append(entity_id)
    return found


def build_works_on(rows: Iterable[tuple[str, str, int]]) -> Projection:
    p = Projection()
    for person_id, project_id, weight in rows:
        p.rel(RelKey("WORKS_ON", _PERSON, _ENTITY), person_id, project_id, {"weight": weight})
    return p


# --- writer / reader -------------------------------------------------------------------------


def _batches[T](items: Sequence[T], size: int = BATCH_SIZE) -> Iterator[Sequence[T]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


class GraphStore:
    """Neo4j writes and reads for the projection. The driver is injected."""

    def __init__(self, driver: Driver, *, database: str | None = None) -> None:
        self._driver = driver
        self._database = database

    def run(self, query: str, **params: Any) -> list[dict[str, Any]]:
        records, _, _ = self._driver.execute_query(
            query, parameters_=params, database_=self._database
        )
        return [record.data() for record in records]

    def ensure_schema(self) -> None:
        for statement in SCHEMA_STATEMENTS:
            self.run(statement)

    # -- writes -----------------------------------------------------------------------------

    def write(self, projection: Projection) -> None:
        for node_key, rows in projection.nodes.items():
            extra = "".join(f" SET n:{label}" for label in node_key.extra_labels)
            query = (
                f"UNWIND $rows AS row MERGE (n:{node_key.label} {{{node_key.key}: row.id}}) "
                f"SET n += row.props{extra}"
            )
            payload = [{"id": id_, "props": props} for id_, props in rows.items()]
            for batch in _batches(payload):
                self.run(query, rows=list(batch))
        for rel_key, edges in projection.rels.items():
            (src_label, src_key), (dst_label, dst_key) = rel_key.src, rel_key.dst
            query = (
                f"UNWIND $rows AS row "
                f"MATCH (a:{src_label} {{{src_key}: row.src}}) "
                f"MATCH (b:{dst_label} {{{dst_key}: row.dst}}) "
                f"MERGE (a)-[r:{rel_key.type}]->(b) SET r += row.props"
            )
            payload = [{"src": s, "dst": d, "props": props} for (s, d), props in edges.items()]
            for batch in _batches(payload):
                self.run(query, rows=list(batch))

    def clear_documents(self, doc_ids: Sequence[str]) -> None:
        """Per-doc replace: drop the docs' outcome nodes and every edge they own.

        Incoming doc-to-doc links from other documents are kept (DATA-MODEL Ã‚Â§10).
        """
        for batch in _batches(list(doc_ids)):
            self.run(
                "MATCH (d:Document)-[:HAS_ACTION|DECIDED]->(o) WHERE d.doc_id IN $ids "
                "DETACH DELETE o",
                ids=list(batch),
            )
            self.run(
                "MATCH (d:Document)-[r]-(x) WHERE d.doc_id IN $ids "
                "AND NOT (endNode(r) = d AND x:Document AND type(r) IN $links) DELETE r",
                ids=list(batch),
                links=list(LINK_TYPES),
            )

    def delete_documents(self, doc_ids: Sequence[str]) -> None:
        self.clear_documents(doc_ids)
        for batch in _batches(list(doc_ids)):
            self.run("MATCH (d:Document) WHERE d.doc_id IN $ids DETACH DELETE d", ids=list(batch))

    def delete_links(self, links: Sequence[tuple[str, str, str]]) -> None:
        by_type: dict[str, list[dict[str, str]]] = {}
        for src, dst, type_ in links:
            by_type.setdefault(type_, []).append({"src": src, "dst": dst})
        for type_, rows in by_type.items():
            if type_ not in LINK_TYPES:
                continue
            query = (
                f"UNWIND $rows AS row MATCH (a:Document {{doc_id: row.src}})"
                f"-[r:{type_}]->(b:Document {{doc_id: row.dst}}) DELETE r"
            )
            for batch in _batches(rows):
                self.run(query, rows=list(batch))

    def replace_works_on(self, projection: Projection) -> None:
        self.run("MATCH (:Person)-[r:WORKS_ON]->() DELETE r")
        self.write(projection)

    def set_document_flags(self, flags: Sequence[Mapping[str, Any]]) -> None:
        for batch in _batches(list(flags)):
            self.run(
                "UNWIND $rows AS row MATCH (d:Document {doc_id: row.doc_id}) "
                "SET d.is_latest = row.is_latest",
                rows=[dict(r) for r in batch],
            )

    def remove_stale(self, keep: Mapping[str, Sequence[str]]) -> None:
        """Delete nodes of a label whose key isn't in `keep[label]` (labels: Document, Person,
        Entity, Topic); then orphaned structural nodes."""
        keys = {
            "Document": "doc_id",
            "Person": "person_id",
            "Entity": "entity_id",
            "Topic": "topic_id",
        }
        for label, ids in keep.items():
            query = f"MATCH (n:{label}) WHERE NOT n.{keys[label]} IN $ids DETACH DELETE n"
            self.run(query, ids=list(ids))
        for label in ("Container", "Thread", "Team", "ActionItem", "Decision"):
            self.run(f"MATCH (n:{label}) WHERE NOT (n)--() DELETE n")

    # -- reads ------------------------------------------------------------------------------

    def label_counts(self) -> dict[str, int]:
        counts = {}
        for label in CHECKED_LABELS:
            rows = self.run(f"MATCH (n:{label}) RETURN count(n) AS c")
            counts[label] = int(rows[0]["c"]) if rows else 0
        return counts

    def edge_sets(self) -> dict[str, set[tuple[str, str]]]:
        edges: dict[str, set[tuple[str, str]]] = {}
        src, dst = _ANY_KEY.format(v="a"), _ANY_KEY.format(v="b")
        for rel_type in CHECKED_REL_TYPES:
            rows = self.run(f"MATCH (a)-[r:{rel_type}]->(b) RETURN {src} AS s, {dst} AS d")
            edges[rel_type] = {(str(r["s"]), str(r["d"])) for r in rows}
        return edges

    def edge_counts(self) -> dict[str, int]:
        counts = {}
        for rel_type in CHECKED_REL_TYPES:
            rows = self.run(f"MATCH ()-[r:{rel_type}]->() RETURN count(r) AS c")
            counts[rel_type] = int(rows[0]["c"]) if rows else 0
        return counts


class Neo4jNameSearch:
    """`resolve.FullTextSearch` over the `names` full-text index."""

    def __init__(self, store: GraphStore) -> None:
        self._store = store

    def search(
        self, name: str, *, kind: RegistryKind, type: str | None, limit: int
    ) -> list[tuple[str, float]]:
        query = lucene_query(name)
        if not query:
            return []
        if kind == "person":
            label = "Person"
        elif kind == "topic":
            label = "Topic"
        else:
            label = ENTITY_LABEL.get(type or "", "Entity")
        rows = self._store.run(
            "CALL db.index.fulltext.queryNodes('names', $q) YIELD node, score "
            "WHERE $label IN labels(node) "
            "RETURN coalesce(node.person_id, node.entity_id, node.topic_id) AS id, score "
            "ORDER BY score DESC LIMIT $limit",
            q=query,
            label=label,
            limit=limit,
        )
        return [(str(r["id"]), float(r["score"])) for r in rows]

    def search_titles(self, text: str, *, limit: int) -> list[tuple[str, str, float]]:
        query = lucene_query(text)
        if not query:
            return []
        rows = self._store.run(
            "CALL db.index.fulltext.queryNodes('docTitles', $q) YIELD node, score "
            "WHERE node.session_id IS NULL "
            "RETURN node.doc_id AS id, node.title AS title, score ORDER BY score DESC LIMIT $limit",
            q=query,
            limit=limit,
        )
        return [(str(r["id"]), str(r["title"]), float(r["score"])) for r in rows]


_LUCENE_SPECIAL = set('+-&|!(){}[]^"~*?:\\/')


def lucene_query(text: str) -> str:
    """Escape a free-text name into an OR query of its terms."""
    cleaned = "".join(f"\\{c}" if c in _LUCENE_SPECIAL else c for c in text)
    terms = [t for t in cleaned.split() if t.upper() not in {"AND", "OR", "NOT"}]
    return " ".join(terms)


# --- verification ----------------------------------------------------------------------------


def edge_hash(edges: Iterable[tuple[str, str]]) -> str:
    digest = hashlib.sha256()
    for src, dst in sorted(edges):
        digest.update(f"{src}\x1f{dst}\x1e".encode())
    return digest.hexdigest()


def diff_projection(
    expected: Projection,
    actual_labels: Mapping[str, int],
    actual_edges: Mapping[str, set[tuple[str, str]]],
) -> list[str]:
    """Human-readable drift lines; empty when Neo4j matches the projection of Postgres."""
    drift = []
    expected_labels = expected.label_counts()
    for label in CHECKED_LABELS:
        want, got = expected_labels.get(label, 0), actual_labels.get(label, 0)
        if want != got:
            drift.append(f"nodes :{label}: expected {want}, found {got}")
    expected_edges = expected.edge_sets()
    for rel_type in CHECKED_REL_TYPES:
        want_edges = expected_edges.get(rel_type, set())
        got_edges = actual_edges.get(rel_type, set())
        if edge_hash(want_edges) != edge_hash(got_edges):
            missing, extra = len(want_edges - got_edges), len(got_edges - want_edges)
            drift.append(
                f"edges :{rel_type}: expected {len(want_edges)}, found {len(got_edges)} "
                f"({missing} missing, {extra} unexpected)"
            )
    return drift
