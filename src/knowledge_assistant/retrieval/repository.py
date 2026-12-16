"""Postgres reads for retrieval: the only place that runs SQL against schema `docs`.

Every statement carries the caller's compiled filters (ACL first), including hydration queries,
so no row ever leaves this module before the ACL is applied. Values are bound parameters only.
"""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    ColumnClause,
    ColumnElement,
    Connection,
    Engine,
    Float,
    and_,
    bindparam,
    func,
    literal_column,
    select,
    text,
)

from knowledge_assistant.retrieval.filters import CompiledFilters, day_bounds
from knowledge_assistant.retrieval.schema import (
    EMBEDDING_DIM,
    action_items,
    chunks,
    decisions,
    doc_links,
    doc_people,
    documents,
    entities,
    people,
    topics,
)

# Constant SQL (no user input): the FTS configuration and the HNSW session settings.
TS_CONFIG: ColumnClause[Any] = literal_column("'english'::regconfig")
HEADLINE_OPTIONS = "MaxWords=35, MinWords=12, MaxFragments=2, FragmentDelimiter=' … '"
HNSW_EF_SEARCH = text("SET LOCAL hnsw.ef_search = 80")
HNSW_ITERATIVE_SCAN = text("SET LOCAL hnsw.iterative_scan = relaxed_order")
SNIPPET_CHARS = 300

_from_chunks = chunks.join(documents, documents.c.doc_id == chunks.c.doc_id)


@dataclass(frozen=True)
class ChunkScore:
    chunk_id: str
    doc_id: str
    score: float


@dataclass(frozen=True)
class ChunkRow:
    chunk_id: str
    doc_id: str
    text: str
    section_path: str
    char_start: int
    char_end: int
    speakers: list[str]
    event_at: datetime | None


@dataclass(frozen=True)
class DocRow:
    doc_id: str
    title: str
    sub_type: str
    category: str
    source_system: str
    source_url: str
    format: str
    event_at: datetime
    container_id: str
    topic_ids: list[str]
    entity_ids: list[str]
    people: dict[str, list[str]] = field(default_factory=dict)


def tsquery(query: str) -> ColumnElement[object]:
    return func.websearch_to_tsquery(TS_CONFIG, bindparam("q", query))


class SearchRepository:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    # --- ranking stages -------------------------------------------------------------------

    def fts_chunks(self, query: str, where: CompiledFilters, limit: int) -> list[ChunkScore]:
        """Chunks matching `websearch_to_tsquery('english', q)`, ranked by `ts_rank_cd`."""
        tsq = tsquery(query)
        rank = func.ts_rank_cd(chunks.c.tsv, tsq, type_=Float).label("score")
        stmt = (
            select(chunks.c.chunk_id, chunks.c.doc_id, rank)
            .select_from(_from_chunks)
            .where(where.chunk_where(), chunks.c.tsv.bool_op("@@")(tsq))
            .order_by(rank.desc(), chunks.c.chunk_id)
            .limit(limit)
        )
        with self._engine.connect() as conn:
            rows = conn.execute(stmt).all()
        return [ChunkScore(str(r.chunk_id), str(r.doc_id), float(r.score)) for r in rows]

    def semantic_chunks(
        self, vector: Sequence[float], where: CompiledFilters, limit: int
    ) -> list[ChunkScore]:
        """Nearest chunks by cosine distance over HNSW, filters in the same statement.

        `relaxed_order` iterative scan keeps recall under selective filters; its results may be
        slightly out of order, so callers re-sort by score.
        """
        distance = _distance(vector)
        stmt = (
            select(chunks.c.chunk_id, chunks.c.doc_id, distance)
            .select_from(_from_chunks)
            .where(where.chunk_where())
            .order_by(distance)
            .limit(limit)
        )
        with self._engine.begin() as conn:
            _tune_hnsw(conn)
            rows = conn.execute(stmt).all()
        hits = [ChunkScore(str(r.chunk_id), str(r.doc_id), 1.0 - float(r.distance)) for r in rows]
        return sorted(hits, key=lambda h: (-h.score, h.chunk_id))

    def best_chunks_for_docs(
        self,
        doc_ids: Sequence[str],
        where: CompiledFilters,
        *,
        vector: Sequence[float] | None,
    ) -> list[ChunkScore]:
        """One chunk per (visible, filter-passing) doc: nearest to the query, else the first."""
        if not doc_ids:
            return []
        in_set = documents.c.doc_id.in_(sorted(set(doc_ids)))
        if vector is not None:
            distance = _distance(vector)
            stmt = (
                select(chunks.c.chunk_id, chunks.c.doc_id, (1.0 - distance).label("score"))
                .select_from(_from_chunks)
                .where(where.chunk_where(), in_set)
                .distinct(chunks.c.doc_id)
                .order_by(chunks.c.doc_id, distance)
            )
        else:
            stmt = (
                select(chunks.c.chunk_id, chunks.c.doc_id, literal_column("0.0").label("score"))
                .select_from(_from_chunks)
                .where(where.chunk_where(), in_set)
                .distinct(chunks.c.doc_id)
                .order_by(chunks.c.doc_id, chunks.c.ord)
            )
        with self._engine.connect() as conn:
            rows = conn.execute(stmt).all()
        return [ChunkScore(str(r.chunk_id), str(r.doc_id), float(r.score)) for r in rows]

    # --- hydration ------------------------------------------------------------------------

    def headlines(
        self, query: str, chunk_ids: Sequence[str], where: CompiledFilters
    ) -> dict[str, str]:
        """`ts_headline` snippets for the given chunks (only the final page, it is costly)."""
        if not chunk_ids:
            return {}
        headline = func.ts_headline(
            TS_CONFIG, chunks.c.text, tsquery(query), bindparam("opts", HEADLINE_OPTIONS)
        ).label("headline")
        stmt = (
            select(chunks.c.chunk_id, headline)
            .select_from(_from_chunks)
            .where(where.chunk_where(), chunks.c.chunk_id.in_(sorted(set(chunk_ids))))
        )
        with self._engine.connect() as conn:
            return {str(r.chunk_id): str(r.headline) for r in conn.execute(stmt)}

    def chunk_rows(self, chunk_ids: Sequence[str], where: CompiledFilters) -> dict[str, ChunkRow]:
        if not chunk_ids:
            return {}
        stmt = (
            select(
                chunks.c.chunk_id,
                chunks.c.doc_id,
                chunks.c.text,
                chunks.c.section_path,
                chunks.c.char_start,
                chunks.c.char_end,
                chunks.c.speakers,
                chunks.c.event_at,
            )
            .select_from(_from_chunks)
            .where(where.chunk_where(), chunks.c.chunk_id.in_(sorted(set(chunk_ids))))
        )
        with self._engine.connect() as conn:
            rows = conn.execute(stmt).all()
        return {
            str(r.chunk_id): ChunkRow(
                chunk_id=str(r.chunk_id),
                doc_id=str(r.doc_id),
                text=r.text or "",
                section_path=r.section_path or "",
                char_start=int(r.char_start or 0),
                char_end=int(r.char_end or 0),
                speakers=list(r.speakers or []),
                event_at=r.event_at,
            )
            for r in rows
        }

    def doc_rows(self, doc_ids: Sequence[str], where: CompiledFilters) -> dict[str, DocRow]:
        """Document metadata plus role -> display names, for visible docs only."""
        if not doc_ids:
            return {}
        in_set = documents.c.doc_id.in_(sorted(set(doc_ids)))
        doc_stmt = select(
            documents.c.doc_id,
            documents.c.title,
            documents.c.sub_type,
            documents.c.category,
            documents.c.source_system,
            documents.c.source_url,
            documents.c.format,
            documents.c.event_at,
            documents.c.container_id,
            documents.c.topic_ids,
            documents.c.entity_ids,
        ).where(where.doc_where(), in_set)
        people_stmt = (
            select(
                doc_people.c.doc_id,
                doc_people.c.role,
                func.coalesce(people.c.display_name, doc_people.c.person_id).label("name"),
            )
            .select_from(
                doc_people.join(documents, documents.c.doc_id == doc_people.c.doc_id).outerjoin(
                    people, people.c.person_id == doc_people.c.person_id
                )
            )
            .where(where.doc_where(), in_set)
            .order_by(doc_people.c.doc_id, doc_people.c.role, "name")
        )
        with self._engine.connect() as conn:
            doc_result = conn.execute(doc_stmt).all()
            people_result = conn.execute(people_stmt).all()
        roles: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        for r in people_result:
            roles[str(r.doc_id)][str(r.role)].append(str(r.name))
        return {
            str(r.doc_id): DocRow(
                doc_id=str(r.doc_id),
                title=r.title or "",
                sub_type=str(r.sub_type),
                category=str(r.category),
                source_system=str(r.source_system),
                source_url=r.source_url or "",
                format=str(r.format),
                event_at=r.event_at,
                container_id=r.container_id or "",
                topic_ids=list(r.topic_ids or []),
                entity_ids=list(r.entity_ids or []),
                people=dict(roles.get(str(r.doc_id), {})),
            )
            for r in doc_result
        }

    def supersedes_pairs(
        self, doc_ids: Sequence[str], where: CompiledFilters
    ) -> list[tuple[str, str]]:
        """`(new, old)` SUPERSEDES links where both ends are in `doc_ids` and visible."""
        if len(doc_ids) < 2:
            return []
        ids = sorted(set(doc_ids))
        stmt = (
            select(doc_links.c.src_doc_id, doc_links.c.dst_doc_id)
            .select_from(doc_links.join(documents, documents.c.doc_id == doc_links.c.src_doc_id))
            .where(
                where.doc_where(),
                doc_links.c.type == "SUPERSEDES",
                doc_links.c.src_doc_id.in_(ids),
                doc_links.c.dst_doc_id.in_(ids),
            )
        )
        with self._engine.connect() as conn:
            return [(str(r.src_doc_id), str(r.dst_doc_id)) for r in conn.execute(stmt)]

    def visible_doc_ids(self, doc_ids: Sequence[str], where: CompiledFilters) -> set[str]:
        if not doc_ids:
            return set()
        stmt = select(documents.c.doc_id).where(
            and_(where.doc_where(), documents.c.doc_id.in_(sorted(set(doc_ids))))
        )
        with self._engine.connect() as conn:
            return {str(r.doc_id) for r in conn.execute(stmt)}


def _distance(vector: Sequence[float]) -> ColumnElement[float]:
    qvec = bindparam("qvec", list(vector), type_=Vector(EMBEDDING_DIM))
    return chunks.c.embedding.op("<=>", return_type=Float)(qvec).label("distance")


def _tune_hnsw(conn: Connection) -> None:
    """Transaction-local HNSW settings (DATA-MODEL §6): wider beam, iterative filtered scan."""
    conn.execute(HNSW_EF_SEARCH)
    conn.execute(HNSW_ITERATIVE_SCAN)


def snippet_from_text(text_value: str, limit: int = SNIPPET_CHARS) -> str:
    """Best-chunk snippet for non-FTS results: the chunk text cut at a word boundary."""
    collapsed = " ".join(text_value.split())
    if len(collapsed) <= limit:
        return collapsed
    cut = collapsed[:limit].rsplit(" ", 1)[0]
    return cut + " …"


@dataclass(frozen=True)
class FacetData:
    facets: dict[str, list[tuple[str, str, int]]]
    date_min: datetime | None
    date_max: datetime | None


@dataclass(frozen=True)
class ActionItemRow:
    id: str
    doc_id: str
    doc_title: str
    text: str
    owner_person_id: str | None
    owner_name: str | None
    due: date | None
    status: str


@dataclass(frozen=True)
class DecisionRow:
    id: str
    doc_id: str
    doc_title: str
    text: str
    decided_by: str | None
    decided_at: datetime | None


OUTCOME_LIMIT = 200


class OutcomeRepository:
    """Facets, action items and decisions: every query joins `documents` under the ACL."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def filter_options(self, where: CompiledFilters) -> FacetData:
        visible = (
            select(
                documents.c.doc_id,
                documents.c.format,
                documents.c.category,
                documents.c.sub_type,
                documents.c.container_id,
                documents.c.owning_team,
                documents.c.person_ids,
                documents.c.topic_ids,
                documents.c.entity_ids,
                documents.c.event_at,
            )
            .where(where.doc_where())
            .cte("visible")
        )
        column_facets = {
            "formats": visible.c.format,
            "categories": visible.c.category,
            "sub_types": visible.c.sub_type,
            "containers": visible.c.container_id,
            "teams": visible.c.owning_team,
        }
        array_facets = {
            "people": (visible.c.person_ids, people.c.person_id, people.c.display_name),
            "topics": (visible.c.topic_ids, topics.c.topic_id, topics.c.label),
            "entities": (visible.c.entity_ids, entities.c.entity_id, entities.c.name),
        }
        out: dict[str, list[tuple[str, str, int]]] = {}
        with self._engine.connect() as conn:
            for name, column in column_facets.items():
                count = func.count().label("n")
                stmt = (
                    select(column.label("value"), count)
                    .where(column.is_not(None))
                    .group_by(column)
                    .order_by(count.desc(), column)
                )
                out[name] = [(str(r.value), str(r.value), int(r.n)) for r in conn.execute(stmt)]
            for name, (array, key, label) in array_facets.items():
                unnested = select(visible.c.doc_id, func.unnest(array).label("value")).subquery(
                    "unnested"
                )
                count = func.count(func.distinct(unnested.c.doc_id)).label("n")
                shown = func.coalesce(label, unnested.c.value).label("label")
                stmt = (
                    select(unnested.c.value, shown, count)
                    .select_from(unnested.outerjoin(key.table, key == unnested.c.value))
                    .group_by(unnested.c.value, label)
                    .order_by(count.desc(), unnested.c.value)
                )
                out[name] = [(str(r.value), str(r.label), int(r.n)) for r in conn.execute(stmt)]
            bounds = conn.execute(
                select(func.min(visible.c.event_at), func.max(visible.c.event_at))
            ).one()
        return FacetData(out, bounds[0], bounds[1])

    def action_items(
        self,
        where: CompiledFilters,
        *,
        owner: str | None,
        status: str | None,
        due_from: date | None,
        due_to: date | None,
        entities: Sequence[str],
    ) -> list[ActionItemRow]:
        conditions: list[ColumnElement[bool]] = [where.doc_where()]
        if owner is not None:
            conditions.append(action_items.c.owner_person_id == owner)
        if status is not None:
            conditions.append(action_items.c.status == status)
        if due_from is not None:
            conditions.append(action_items.c.due >= due_from)
        if due_to is not None:
            conditions.append(action_items.c.due <= due_to)
        if entities:
            conditions.append(documents.c.entity_ids.overlap(sorted(set(entities))))
        stmt = (
            select(
                action_items.c.id,
                action_items.c.doc_id,
                documents.c.title,
                action_items.c.text,
                action_items.c.owner_person_id,
                people.c.display_name,
                action_items.c.due,
                action_items.c.status,
            )
            .select_from(
                action_items.join(documents, documents.c.doc_id == action_items.c.doc_id).outerjoin(
                    people, people.c.person_id == action_items.c.owner_person_id
                )
            )
            .where(*conditions)
            .order_by(action_items.c.due.asc().nulls_last(), action_items.c.id)
            .limit(OUTCOME_LIMIT)
        )
        with self._engine.connect() as conn:
            rows = conn.execute(stmt).all()
        return [
            ActionItemRow(
                id=str(r.id),
                doc_id=str(r.doc_id),
                doc_title=r.title or "",
                text=r.text or "",
                owner_person_id=r.owner_person_id,
                owner_name=r.display_name,
                due=r.due,
                status=str(r.status),
            )
            for r in rows
        ]

    def decisions(
        self,
        where: CompiledFilters,
        *,
        entities: Sequence[str],
        date_from: date | None,
        date_to: date | None,
        containers: Sequence[str],
    ) -> list[DecisionRow]:
        conditions: list[ColumnElement[bool]] = [where.doc_where()]
        start, end = day_bounds(date_from, date_to)
        if start is not None:
            conditions.append(decisions.c.decided_at >= start)
        if end is not None:
            conditions.append(decisions.c.decided_at < end)
        if entities:
            conditions.append(documents.c.entity_ids.overlap(sorted(set(entities))))
        if containers:
            conditions.append(documents.c.container_id.in_(sorted(set(containers))))
        decided_by = func.coalesce(people.c.display_name, decisions.c.decided_by_person_id)
        stmt = (
            select(
                decisions.c.id,
                decisions.c.doc_id,
                documents.c.title,
                decisions.c.text,
                decided_by.label("decided_by"),
                decisions.c.decided_at,
            )
            .select_from(
                decisions.join(documents, documents.c.doc_id == decisions.c.doc_id).outerjoin(
                    people, people.c.person_id == decisions.c.decided_by_person_id
                )
            )
            .where(*conditions)
            .order_by(decisions.c.decided_at.desc().nulls_last(), decisions.c.id)
            .limit(OUTCOME_LIMIT)
        )
        with self._engine.connect() as conn:
            rows = conn.execute(stmt).all()
        return [
            DecisionRow(
                id=str(r.id),
                doc_id=str(r.doc_id),
                doc_title=r.title or "",
                text=r.text or "",
                decided_by=r.decided_by,
                decided_at=r.decided_at,
            )
            for r in rows
        ]
