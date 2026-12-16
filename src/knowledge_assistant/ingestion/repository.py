"""Postgres access for schema `docs` (DATA-MODEL §6). The only module touching these tables.

Table definitions mirror migration 0004 (the migration is the source of truth for DDL; the
generated `chunks.tsv` column is never written so it is not declared here).
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict
from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    Column,
    Connection,
    Date,
    DateTime,
    Float,
    Integer,
    MetaData,
    Table,
    Text,
    bindparam,
    delete,
    func,
    select,
    text,
    tuple_,
    update,
)
from sqlalchemy.dialects.postgresql import ARRAY, INT4RANGE, JSONB, UUID, Range, insert

from knowledge_assistant.ingestion.models import (
    DocumentWrite,
    EntityRow,
    LinkRow,
    MentionRow,
    PersonRow,
    TopicRow,
)

SCHEMA = "docs"
EMBEDDING_DIM = 384

metadata = MetaData(schema=SCHEMA)

documents = Table(
    "documents",
    metadata,
    Column("doc_id", Text, primary_key=True),
    Column("sub_type", Text, nullable=False),
    Column("category", Text, nullable=False),
    Column("title", Text, nullable=False),
    Column("source_system", Text, nullable=False),
    Column("source_url", Text, nullable=False),
    Column("format", Text, nullable=False),
    Column("language", Text, nullable=False),
    Column("container_kind", Text, nullable=False),
    Column("container_id", Text, nullable=False),
    Column("owning_team", Text, nullable=False),
    Column("sensitivity", Text, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
    Column("event_at", DateTime(timezone=True), nullable=False),
    Column("version", Text),
    Column("is_latest", Boolean, nullable=False),
    Column("thread_id", Text),
    Column("series_id", Text),
    Column("parent_id", Text),
    Column("access_item_ids", ARRAY(Text), nullable=False),
    Column("person_ids", ARRAY(Text), nullable=False),
    Column("topic_ids", ARRAY(Text), nullable=False),
    Column("entity_ids", ARRAY(Text), nullable=False),
    Column("attributes", JSONB, nullable=False),
    Column("summary_1line", Text),
    Column("content_hash", Text, nullable=False),
    Column("owner_user_id", UUID(as_uuid=True)),
    Column("session_id", UUID(as_uuid=True)),
    Column("ingested_at", DateTime(timezone=True), nullable=False),
    Column("doc_embedding", Vector(EMBEDDING_DIM)),
    Column("supersedes", Text),
    Column("reference_ids", ARRAY(Text), nullable=False),
    Column("attachment_ids", ARRAY(Text), nullable=False),
)

people = Table(
    "people",
    metadata,
    Column("person_id", Text, primary_key=True),
    Column("username", Text),
    Column("display_name", Text, nullable=False),
    Column("email", Text),
    Column("aliases", ARRAY(Text), nullable=False),
    Column("is_external", Boolean, nullable=False),
    Column("org_id", Text),
    Column("team_id", Text),
)

entities = Table(
    "entities",
    metadata,
    Column("entity_id", Text, primary_key=True),
    Column("type", Text, nullable=False),
    Column("name", Text, nullable=False),
    Column("aliases", ARRAY(Text), nullable=False),
    Column("provisional", Boolean, nullable=False),
)

topics = Table(
    "topics",
    metadata,
    Column("topic_id", Text, primary_key=True),
    Column("label", Text, nullable=False),
    Column("aliases", ARRAY(Text), nullable=False),
)

doc_people = Table(
    "doc_people",
    metadata,
    Column("doc_id", Text, primary_key=True),
    Column("person_id", Text, primary_key=True),
    Column("role", Text, primary_key=True),
    Column("attrs", JSONB, nullable=False),
    Column("source", Text, nullable=False),
)

doc_entities = Table(
    "doc_entities",
    metadata,
    Column("doc_id", Text, primary_key=True),
    Column("entity_id", Text, primary_key=True),
    Column("role", Text, primary_key=True),
    Column("source", Text, nullable=False),
    Column("confidence", Float, nullable=False),
)

doc_topics = Table(
    "doc_topics",
    metadata,
    Column("doc_id", Text, primary_key=True),
    Column("topic_id", Text, primary_key=True),
    Column("source", Text, nullable=False),
    Column("confidence", Float, nullable=False),
)

doc_dates = Table(
    "doc_dates",
    metadata,
    Column("doc_id", Text, primary_key=True),
    Column("kind", Text, primary_key=True),
    Column("at", DateTime(timezone=True), primary_key=True),
    Column("source", Text, nullable=False),
)

doc_links = Table(
    "doc_links",
    metadata,
    Column("src_doc_id", Text, primary_key=True),
    Column("dst_doc_id", Text, primary_key=True),
    Column("type", Text, primary_key=True),
    Column("source", Text, nullable=False),
    Column("confidence", Float, nullable=False),
    Column("evidence", Text),
)

action_items = Table(
    "action_items",
    metadata,
    Column("id", Text, primary_key=True),
    Column("doc_id", Text, nullable=False),
    Column("text", Text, nullable=False),
    Column("owner_person_id", Text),
    Column("due", Date),
    Column("status", Text, nullable=False),
    Column("span", INT4RANGE, nullable=False),
)

decisions = Table(
    "decisions",
    metadata,
    Column("id", Text, primary_key=True),
    Column("doc_id", Text, nullable=False),
    Column("text", Text, nullable=False),
    Column("decided_by_person_id", Text),
    Column("decided_at", DateTime(timezone=True)),
    Column("span", INT4RANGE, nullable=False),
)

chunks = Table(
    "chunks",
    metadata,
    Column("chunk_id", Text, primary_key=True),
    Column("doc_id", Text, nullable=False),
    Column("ord", Integer, nullable=False),
    Column("text", Text, nullable=False),
    Column("section_path", Text, nullable=False),
    Column("char_start", Integer, nullable=False),
    Column("char_end", Integer, nullable=False),
    Column("speakers", ARRAY(Text), nullable=False),
    Column("event_at", DateTime(timezone=True)),
    Column("embedding", Vector(EMBEDDING_DIM), nullable=False),
)

doc_mentions = Table(
    "doc_mentions",
    metadata,
    Column("doc_id", Text, primary_key=True),
    Column("ord", Integer, primary_key=True),
    Column("text", Text, nullable=False),
    Column("span", INT4RANGE, nullable=False),
    Column("follow_up", Boolean, nullable=False),
)

extraction_cache = Table(
    "extraction_cache",
    metadata,
    Column("content_hash", Text, primary_key=True),
    Column("schema_version", Text, nullable=False),
    Column("model", Text, nullable=False),
    Column("payload", JSONB, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

# Child tables replaced wholesale on re-ingest (doc_links: outgoing only; incoming are kept).
_CHILD_TABLES = (chunks, doc_people, doc_entities, doc_topics, doc_dates, action_items, decisions)


def _span(span: tuple[int, int]) -> Range[int]:
    return Range(span[0], span[1], bounds="[)")


# --- registries ------------------------------------------------------------------------------


def upsert_people(conn: Connection, rows: Sequence[PersonRow]) -> None:
    if not rows:
        return
    stmt = insert(people).values([_person_values(row) for row in rows])
    conn.execute(
        stmt.on_conflict_do_update(
            index_elements=[people.c.person_id],
            set_={c: stmt.excluded[c] for c in _person_values(rows[0]) if c != "person_id"},
        )
    )


def _person_values(row: PersonRow) -> dict[str, Any]:
    values = asdict(row)
    values["aliases"] = list(row.aliases)
    return values


def upsert_entities(conn: Connection, rows: Sequence[EntityRow], *, overwrite: bool) -> None:
    """Seed rows overwrite; provisional rows never replace an existing entity."""
    if not rows:
        return
    values = [{**asdict(row), "aliases": list(row.aliases)} for row in rows]
    stmt = insert(entities).values(values)
    if overwrite:
        conn.execute(
            stmt.on_conflict_do_update(
                index_elements=[entities.c.entity_id],
                set_={
                    "type": stmt.excluded.type,
                    "name": stmt.excluded.name,
                    "aliases": stmt.excluded.aliases,
                    "provisional": stmt.excluded.provisional,
                },
            )
        )
    else:
        conn.execute(stmt.on_conflict_do_nothing(index_elements=[entities.c.entity_id]))


def upsert_topics(conn: Connection, rows: Sequence[TopicRow]) -> None:
    if not rows:
        return
    values = [{**asdict(row), "aliases": list(row.aliases)} for row in rows]
    stmt = insert(topics).values(values)
    conn.execute(
        stmt.on_conflict_do_update(
            index_elements=[topics.c.topic_id],
            set_={"label": stmt.excluded.label, "aliases": stmt.excluded.aliases},
        )
    )


def load_people(conn: Connection) -> list[PersonRow]:
    return [
        PersonRow(
            person_id=r.person_id,
            display_name=r.display_name,
            username=r.username,
            email=r.email,
            aliases=tuple(r.aliases or ()),
            is_external=r.is_external,
            org_id=r.org_id,
            team_id=r.team_id,
        )
        for r in conn.execute(select(people)).all()
    ]


def load_entities(conn: Connection) -> list[EntityRow]:
    return [
        EntityRow(r.entity_id, r.type, r.name, tuple(r.aliases or ()), r.provisional)
        for r in conn.execute(select(entities)).all()
    ]


def load_topics(conn: Connection) -> list[TopicRow]:
    return [
        TopicRow(r.topic_id, r.label, tuple(r.aliases or ()))
        for r in conn.execute(select(topics)).all()
    ]


def get_person(conn: Connection, person_id: str) -> PersonRow | None:
    return next((p for p in _people_where(conn, people.c.person_id == person_id)), None)


def _people_where(conn: Connection, clause: Any) -> list[PersonRow]:
    return [
        PersonRow(
            person_id=r.person_id,
            display_name=r.display_name,
            username=r.username,
            email=r.email,
            aliases=tuple(r.aliases or ()),
            is_external=r.is_external,
            org_id=r.org_id,
            team_id=r.team_id,
        )
        for r in conn.execute(select(people).where(clause)).all()
    ]


def get_entity(conn: Connection, entity_id: str) -> EntityRow | None:
    row = conn.execute(select(entities).where(entities.c.entity_id == entity_id)).first()
    if row is None:
        return None
    return EntityRow(row.entity_id, row.type, row.name, tuple(row.aliases or ()), row.provisional)


# --- documents -------------------------------------------------------------------------------


def content_hashes(conn: Connection) -> dict[str, str]:
    """doc_id -> content_hash for corpus documents (session uploads excluded)."""
    rows = conn.execute(
        select(documents.c.doc_id, documents.c.content_hash).where(documents.c.session_id.is_(None))
    ).all()
    return {r.doc_id: r.content_hash for r in rows}


def write_document(conn: Connection, write: DocumentWrite, *, ingested_at: datetime) -> None:
    """Per-document replace (DATA-MODEL §10). Call inside one transaction.

    The documents row is upserted (not deleted) so incoming links from other docs survive; every
    child row and every outgoing link is deleted and written fresh.
    """
    upsert_people(conn, list(write.new_people))
    upsert_entities(conn, list(write.new_entities), overwrite=False)
    upsert_topics(conn, list(write.new_topics))

    doc = write.document
    doc_id = doc.doc_id
    values = {
        **asdict(doc),
        "access_item_ids": list(doc.access_item_ids),
        "person_ids": list(doc.person_ids),
        "topic_ids": list(doc.topic_ids),
        "entity_ids": list(doc.entity_ids),
        "reference_ids": list(doc.reference_ids),
        "attachment_ids": list(doc.attachment_ids),
        "ingested_at": ingested_at,
    }
    stmt = insert(documents).values(**values, is_latest=True)
    conn.execute(
        stmt.on_conflict_do_update(
            index_elements=[documents.c.doc_id],
            set_={key: stmt.excluded[key] for key in values if key != "doc_id"},
        )
    )

    for table in (*_CHILD_TABLES, doc_mentions):
        conn.execute(delete(table).where(table.c.doc_id == doc_id))
    conn.execute(delete(doc_links).where(doc_links.c.src_doc_id == doc_id))

    _insert(
        conn,
        chunks,
        [
            {
                "chunk_id": c.chunk_id,
                "doc_id": doc_id,
                "ord": c.ord,
                "text": c.text,
                "section_path": c.section_path,
                "char_start": c.char_start,
                "char_end": c.char_end,
                "speakers": list(c.speakers),
                "event_at": c.event_at,
                "embedding": c.embedding,
            }
            for c in write.chunks
        ],
    )
    _insert(
        conn,
        doc_people,
        [
            {
                "doc_id": doc_id,
                "person_id": p.person_id,
                "role": p.role,
                "attrs": p.attrs,
                "source": p.source,
            }
            for p in write.people
        ],
    )
    _insert(
        conn,
        doc_entities,
        [
            {
                "doc_id": doc_id,
                "entity_id": e.entity_id,
                "role": e.role,
                "source": e.source,
                "confidence": e.confidence,
            }
            for e in write.entities
        ],
    )
    _insert(
        conn,
        doc_topics,
        [
            {
                "doc_id": doc_id,
                "topic_id": t.topic_id,
                "source": t.source,
                "confidence": t.confidence,
            }
            for t in write.topics
        ],
    )
    _insert(
        conn,
        doc_dates,
        [{"doc_id": doc_id, "kind": d.kind, "at": d.at, "source": d.source} for d in write.dates],
    )
    _insert(
        conn,
        action_items,
        [
            {
                "id": a.id,
                "doc_id": doc_id,
                "text": a.text,
                "owner_person_id": a.owner_person_id,
                "due": a.due,
                "status": a.status,
                "span": _span(a.span),
            }
            for a in write.action_items
        ],
    )
    _insert(
        conn,
        decisions,
        [
            {
                "id": d.id,
                "doc_id": doc_id,
                "text": d.text,
                "decided_by_person_id": d.decided_by_person_id,
                "decided_at": d.decided_at,
                "span": _span(d.span),
            }
            for d in write.decisions
        ],
    )
    _insert(
        conn,
        doc_mentions,
        [
            {
                "doc_id": doc_id,
                "ord": m.ord,
                "text": m.text,
                "span": _span(m.span),
                "follow_up": m.follow_up,
            }
            for m in write.mentions
        ],
    )


def _insert(conn: Connection, table: Table, rows: list[dict[str, Any]]) -> None:
    if rows:
        conn.execute(insert(table), rows)


def delete_documents(conn: Connection, doc_ids: Iterable[str]) -> int:
    ids = list(doc_ids)
    if not ids:
        return 0
    result = conn.execute(delete(documents).where(documents.c.doc_id.in_(ids)))
    return result.rowcount


# --- extraction cache ------------------------------------------------------------------------


def get_cached_extraction(
    conn: Connection, content_hash: str, schema_version: str
) -> dict[str, Any] | None:
    row = conn.execute(
        select(extraction_cache.c.payload).where(
            extraction_cache.c.content_hash == content_hash,
            extraction_cache.c.schema_version == schema_version,
        )
    ).first()
    return dict(row.payload) if row is not None else None


def put_cached_extraction(
    conn: Connection,
    content_hash: str,
    schema_version: str,
    model: str,
    payload: Mapping[str, Any],
    *,
    created_at: datetime,
) -> None:
    stmt = insert(extraction_cache).values(
        content_hash=content_hash,
        schema_version=schema_version,
        model=model,
        payload=dict(payload),
        created_at=created_at,
    )
    conn.execute(
        stmt.on_conflict_do_update(
            index_elements=[extraction_cache.c.content_hash],
            set_={
                "schema_version": stmt.excluded.schema_version,
                "model": stmt.excluded.model,
                "payload": stmt.excluded.payload,
                "created_at": stmt.excluded.created_at,
            },
        )
    )


# --- corpus-level reads for linking ----------------------------------------------------------


def document_index(conn: Connection) -> list[dict[str, Any]]:
    """The per-doc facts the link pass needs (no bodies)."""
    rows = conn.execute(
        select(
            documents.c.doc_id,
            documents.c.sub_type,
            documents.c.category,
            documents.c.title,
            documents.c.event_at,
            documents.c.thread_id,
            documents.c.series_id,
            documents.c.version,
            documents.c.attributes,
            documents.c.entity_ids,
            documents.c.session_id,
            documents.c.supersedes,
            documents.c.reference_ids,
            documents.c.attachment_ids,
        )
    ).all()
    return [dict(r._mapping) for r in rows]


def doc_mentions_by_doc(conn: Connection) -> dict[str, list[MentionRow]]:
    result: dict[str, list[MentionRow]] = {}
    for r in conn.execute(select(doc_mentions).order_by(doc_mentions.c.doc_id, doc_mentions.c.ord)):
        span = r.span
        result.setdefault(r.doc_id, []).append(
            MentionRow(r.ord, r.text, (int(span.lower), int(span.upper)), r.follow_up)
        )
    return result


def load_links(conn: Connection) -> list[LinkRow]:
    return [
        LinkRow(r.src_doc_id, r.dst_doc_id, r.type, r.source, r.confidence, r.evidence)
        for r in conn.execute(select(doc_links)).all()
    ]


def replace_links(
    conn: Connection, removed: Sequence[LinkRow], upserted: Sequence[LinkRow]
) -> None:
    """Apply a link diff: delete `removed` keys, upsert `upserted` rows."""
    if removed:
        keys = [link.key for link in removed]
        conn.execute(
            delete(doc_links).where(
                tuple_(doc_links.c.src_doc_id, doc_links.c.dst_doc_id, doc_links.c.type).in_(keys)
            )
        )
    if upserted:
        stmt = insert(doc_links).values([asdict(link) for link in upserted])
        conn.execute(
            stmt.on_conflict_do_update(
                index_elements=[doc_links.c.src_doc_id, doc_links.c.dst_doc_id, doc_links.c.type],
                set_={
                    "source": stmt.excluded.source,
                    "confidence": stmt.excluded.confidence,
                    "evidence": stmt.excluded.evidence,
                },
            )
        )


def similar_documents(
    conn: Connection, *, threshold: float, top_k: int
) -> list[tuple[str, str, float]]:
    """(src, dst, cosine) for each corpus doc's top-k neighbours by doc embedding >= threshold."""
    query = text(
        """
        SELECT d.doc_id AS src, n.doc_id AS dst, n.sim
        FROM docs.documents d
        CROSS JOIN LATERAL (
            SELECT o.doc_id, 1 - (o.doc_embedding <=> d.doc_embedding) AS sim
            FROM docs.documents o
            WHERE o.doc_id <> d.doc_id
              AND o.session_id IS NULL
              AND o.doc_embedding IS NOT NULL
            ORDER BY o.doc_embedding <=> d.doc_embedding
            LIMIT :top_k
        ) n
        WHERE d.doc_embedding IS NOT NULL AND n.sim >= :threshold
        """
    )
    rows = conn.execute(query, {"top_k": top_k, "threshold": threshold}).all()
    return [(r.src, r.dst, float(r.sim)) for r in rows]


def refresh_is_latest(conn: Connection) -> None:
    """A doc is latest unless another doc SUPERSEDES it."""
    superseded = (
        select(doc_links.c.dst_doc_id).where(doc_links.c.type == "SUPERSEDES").scalar_subquery()
    )
    conn.execute(update(documents).values(is_latest=documents.c.doc_id.not_in(superseded)))


def link_counts(conn: Connection) -> dict[str, int]:
    rows = conn.execute(select(doc_links.c.type, func.count()).group_by(doc_links.c.type)).all()
    return {str(r[0]): int(r[1]) for r in rows}


# --- report ----------------------------------------------------------------------------------


def coverage_rows(conn: Connection) -> list[dict[str, Any]]:
    """Per corpus doc: sub_type, attributes, roles, date kinds, topic/entity/chunk presence."""
    query = text(
        """
        SELECT d.doc_id, d.sub_type, d.attributes,
               coalesce((SELECT array_agg(DISTINCT p.role) FROM docs.doc_people p
                         WHERE p.doc_id = d.doc_id), '{}') AS roles,
               coalesce((SELECT array_agg(DISTINCT t.kind) FROM docs.doc_dates t
                         WHERE t.doc_id = d.doc_id), '{}') AS date_kinds,
               cardinality(d.topic_ids) AS n_topics,
               cardinality(d.entity_ids) AS n_entities,
               (SELECT count(*) FROM docs.chunks c WHERE c.doc_id = d.doc_id) AS n_chunks
        FROM docs.documents d
        WHERE d.session_id IS NULL
        """
    )
    return [dict(r._mapping) for r in conn.execute(query).all()]


def corpus_doc_ids(conn: Connection) -> set[str]:
    return set(
        conn.execute(select(documents.c.doc_id).where(documents.c.session_id.is_(None)))
        .scalars()
        .all()
    )


def all_doc_ids(conn: Connection) -> list[str]:
    return list(conn.execute(select(documents.c.doc_id).order_by(documents.c.doc_id)).scalars())


# --- graph projection reads ------------------------------------------------------------------

_PROJECTED_DOC_COLUMNS = (
    documents.c.doc_id,
    documents.c.sub_type,
    documents.c.category,
    documents.c.title,
    documents.c.source_url,
    documents.c.container_kind,
    documents.c.container_id,
    documents.c.owning_team,
    documents.c.event_at,
    documents.c.is_latest,
    documents.c.thread_id,
    documents.c.access_item_ids,
    documents.c.entity_ids,
    documents.c.attributes,
    documents.c.session_id,
)


def projection_rows(
    conn: Connection, doc_ids: Sequence[str] | None = None
) -> dict[str, list[dict[str, Any]]]:
    """PG rows the Neo4j projection of `doc_ids` (all docs when None) is built from."""

    def rows(table: Table, column: Any, *columns: Any) -> list[dict[str, Any]]:
        stmt = select(*columns) if columns else select(table)
        if doc_ids is not None:
            stmt = stmt.where(column.in_(bindparam("ids", expanding=True)))
        params = {"ids": list(doc_ids)} if doc_ids is not None else {}
        return [dict(r._mapping) for r in conn.execute(stmt, params).all()]

    containers = conn.execute(
        select(documents.c.container_id, documents.c.container_kind).distinct()
    ).all()
    return {
        "documents": rows(documents, documents.c.doc_id, *_PROJECTED_DOC_COLUMNS),
        "doc_people": rows(doc_people, doc_people.c.doc_id),
        "doc_entities": rows(doc_entities, doc_entities.c.doc_id),
        "doc_topics": rows(doc_topics, doc_topics.c.doc_id),
        "action_items": rows(
            action_items,
            action_items.c.doc_id,
            action_items.c.id,
            action_items.c.doc_id,
            action_items.c.text,
            action_items.c.owner_person_id,
            action_items.c.due,
            action_items.c.status,
        ),
        "decisions": rows(
            decisions,
            decisions.c.doc_id,
            decisions.c.id,
            decisions.c.doc_id,
            decisions.c.text,
            decisions.c.decided_by_person_id,
            decisions.c.decided_at,
        ),
        "doc_links": rows(doc_links, doc_links.c.src_doc_id),
        "containers": [dict(r._mapping) for r in containers],
    }


def registry_rows(conn: Connection) -> dict[str, list[dict[str, Any]]]:
    return {
        "people": [dict(r._mapping) for r in conn.execute(select(people)).all()],
        "entities": [dict(r._mapping) for r in conn.execute(select(entities)).all()],
        "topics": [dict(r._mapping) for r in conn.execute(select(topics)).all()],
    }


def topic_degree(conn: Connection) -> dict[str, int]:
    rows = conn.execute(
        select(doc_topics.c.topic_id, func.count()).group_by(doc_topics.c.topic_id)
    ).all()
    return {str(r[0]): int(r[1]) for r in rows}


def person_project_docs(conn: Connection) -> list[tuple[str, str, str]]:
    """(person_id, project entity_id, doc_id): a person in a non-mention role on a doc about a
    project. Input for the derived WORKS_ON edge."""
    query = text(
        """
        SELECT DISTINCT p.person_id, e.entity_id, p.doc_id
        FROM docs.doc_people p
        JOIN docs.doc_entities e ON e.doc_id = p.doc_id
        JOIN docs.entities x ON x.entity_id = e.entity_id AND x.type = 'project'
        WHERE p.role <> 'mentioned'
        """
    )
    return [(r[0], r[1], r[2]) for r in conn.execute(query).all()]


def is_latest_flags(conn: Connection) -> list[dict[str, Any]]:
    rows = conn.execute(select(documents.c.doc_id, documents.c.is_latest)).all()
    return [{"doc_id": r.doc_id, "is_latest": bool(r.is_latest)} for r in rows]


# --- registry lookups for search_registry ----------------------------------------------------


def container_ids(conn: Connection) -> list[tuple[str, str]]:
    rows = conn.execute(
        select(documents.c.container_id, documents.c.container_kind).distinct()
    ).all()
    return [(r[0], r[1]) for r in rows]


def document_titles(conn: Connection) -> list[tuple[str, str]]:
    rows = conn.execute(
        select(documents.c.doc_id, documents.c.title).where(documents.c.session_id.is_(None))
    ).all()
    return [(r[0], r[1]) for r in rows]
