"""Retrieval orchestration (spec/SPEC-retrieval.md): filters -> signals -> fusion -> results.

`RetrievalService` holds the injected engine-backed repository, embedder and telemetry hooks.
All ranking rules are pure functions in `ranking.py` / `scoring.py`; this module only wires
stages together and times them.
"""

import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal
from uuid import UUID

import structlog
from neo4j import Driver
from sqlalchemy import Engine

from knowledge_assistant.identity import AccessContext
from knowledge_assistant.ingestion import search_registry
from knowledge_assistant.platform import Embedder, Reranker
from knowledge_assistant.retrieval.filters import CompiledFilters, compile_filters
from knowledge_assistant.retrieval.graph import (
    ALL_LINK_TYPES,
    DocsByEntityParams,
    DocsByPersonParams,
    GraphRunner,
    GraphTemplates,
    RelatedDocsParams,
)
from knowledge_assistant.retrieval.mentions import MentionResolver, RegistrySearch
from knowledge_assistant.retrieval.models import (
    ActionItemView,
    ChunkHit,
    ChunkResults,
    DecisionView,
    DocumentHit,
    DocumentResults,
    FacetValue,
    FilterOptions,
    GraphPath,
    GraphResult,
    ResolvedRef,
    RetrievalError,
    SearchFilters,
    SearchRequest,
    TemplateId,
)
from knowledge_assistant.retrieval.ranking import (
    Anchored,
    Candidates,
    Hit,
    Reach,
    add_neighbours,
    apply_demotion,
    assign_scores,
    collect,
    cut,
    doc_scores,
    merge_anchor_paths,
    neighbour_scores,
    ordered,
    superseded_docs,
)
from knowledge_assistant.retrieval.repository import (
    ChunkScore,
    DocRow,
    OutcomeRepository,
    SearchRepository,
    snippet_from_text,
)
from knowledge_assistant.retrieval.scoring import (
    EXPANSION_MAX_HOPS,
    EXPANSION_SEEDS,
    format_path,
    overfetch,
    ranked,
    rerank_pool_size,
)
from knowledge_assistant.telemetry import RetrievalEvent

Recorder = Callable[[RetrievalEvent], None]
TraceIdSource = Callable[[], UUID | None]
Unit = Literal["doc", "chunk"]

_log = structlog.get_logger(__name__)


class StageTimer:
    """Per-stage wall-clock latencies in ms, for `retrieval_events.latency_ms_by_stage`."""

    def __init__(self, clock: Callable[[], float]) -> None:
        self._clock = clock
        self._started = clock()
        self.stages: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = self._clock()
        try:
            yield
        finally:
            self.stages[name] = self.stages.get(name, 0.0) + (self._clock() - start) * 1000.0

    def total_ms(self) -> float:
        return (self._clock() - self._started) * 1000.0


@dataclass
class _Ranked:
    hits: list[Hit]
    where: CompiledFilters
    total_candidates: int
    timer: StageTimer


class RetrievalService:
    def __init__(
        self,
        repository: SearchRepository,
        graph: GraphTemplates,
        embedder: Embedder,
        *,
        reranker: Reranker,
        outcomes: OutcomeRepository,
        record: Recorder,
        trace_id: TraceIdSource,
        registry_search: RegistrySearch = search_registry,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._repo = repository
        self._graph = graph
        self._outcomes = outcomes
        self._embedder = embedder
        self._reranker = reranker
        self._record = record
        self._trace_id = trace_id
        self._clock = clock
        self._mentions = MentionResolver(registry_search, self._visible_doc_ids)

    @classmethod
    def from_connections(
        cls,
        engine: Engine,
        driver: Driver,
        embedder: Embedder,
        reranker: Reranker,
        *,
        record: Recorder,
        trace_id: TraceIdSource,
        registry_search: RegistrySearch = search_registry,
    ) -> "RetrievalService":
        return cls(
            SearchRepository(engine),
            GraphTemplates(GraphRunner(driver).run),
            embedder,
            reranker=reranker,
            outcomes=OutcomeRepository(engine),
            record=record,
            trace_id=trace_id,
            registry_search=registry_search,
        )

    # --- public operations ----------------------------------------------------------------

    def search_documents(self, req: SearchRequest, ctx: AccessContext) -> DocumentResults:
        ranked = self._rank(req, ctx, unit="doc")
        timer = ranked.timer
        with timer.stage("hydrate"):
            hits = self._document_hits(req, ranked)
        latency = timer.total_ms()
        self._emit(req, [h.doc_id for h in hits], [h.score for h in hits], timer, latency)
        return DocumentResults(
            hits=hits,
            total_candidates=ranked.total_candidates,
            latency_ms=latency,
            trace_id=self._trace_id(),
        )

    def retrieve_chunks(self, req: SearchRequest, ctx: AccessContext) -> ChunkResults:
        ranked = self._rank(req, ctx, unit="chunk")
        timer = ranked.timer
        with timer.stage("hydrate"):
            hits = self._chunk_hits(ranked)
        latency = timer.total_ms()
        self._emit(req, [h.doc_id for h in hits], [h.score for h in hits], timer, latency)
        return ChunkResults(hits=hits, latency_ms=latency, trace_id=self._trace_id())

    def list_filter_options(self, ctx: AccessContext) -> FilterOptions:
        """Facet values with counts over the docs `ctx` can see (ACL inside the SQL)."""
        started = self._clock()
        data = self._outcomes.filter_options(compile_filters(SearchFilters(), ctx))
        facets = {
            name: [FacetValue(value=v, label=label, count=n) for v, label, n in rows]
            for name, rows in data.facets.items()
        }
        options = FilterOptions(
            people=facets.get("people", []),
            formats=facets.get("formats", []),
            categories=facets.get("categories", []),
            sub_types=facets.get("sub_types", []),
            containers=facets.get("containers", []),
            teams=facets.get("teams", []),
            topics=facets.get("topics", []),
            entities=facets.get("entities", []),
            date_min=data.date_min.date() if data.date_min else None,
            date_max=data.date_max.date() if data.date_max else None,
        )
        self._record_simple("facets", "", [], started)
        return options

    def list_action_items(
        self,
        ctx: AccessContext,
        *,
        owner: str | None = None,
        status: Literal["open", "done"] | None = None,
        due_from: date | None = None,
        due_to: date | None = None,
        entities: list[str] | None = None,
    ) -> list[ActionItemView]:
        started = self._clock()
        rows = self._outcomes.action_items(
            compile_filters(SearchFilters(), ctx),
            owner=owner,
            status=status,
            due_from=due_from,
            due_to=due_to,
            entities=entities or [],
        )
        views = [
            ActionItemView(
                id=r.id,
                doc_id=r.doc_id,
                doc_title=r.doc_title,
                text=r.text,
                owner_person_id=r.owner_person_id,
                owner_name=r.owner_name,
                due=r.due,
                status="done" if r.status == "done" else "open",
            )
            for r in rows
        ]
        self._record_simple("action_items", owner or "", [v.doc_id for v in views], started)
        return views

    def list_decisions(
        self,
        ctx: AccessContext,
        *,
        entities: list[str] | None = None,
        date_from: date | None = None,
        date_to: date | None = None,
        containers: list[str] | None = None,
    ) -> list[DecisionView]:
        started = self._clock()
        rows = self._outcomes.decisions(
            compile_filters(SearchFilters(), ctx),
            entities=entities or [],
            date_from=date_from,
            date_to=date_to,
            containers=containers or [],
        )
        views = [
            DecisionView(
                id=r.id,
                doc_id=r.doc_id,
                doc_title=r.doc_title,
                text=r.text,
                decided_by=r.decided_by,
                decided_at=r.decided_at,
            )
            for r in rows
        ]
        self._record_simple("decisions", "", [v.doc_id for v in views], started)
        return views

    def resolve_mentions(self, text: str, ctx: AccessContext) -> list[ResolvedRef]:
        started = self._clock()
        refs = self._mentions.resolve(text, ctx)
        latency = (self._clock() - started) * 1000.0
        self._record(
            RetrievalEvent(
                query=text,
                mode="mentions",
                k=len(refs),
                returned_doc_ids=[r.id for r in refs if r.kind == "document"],
                scores=[r.confidence for r in refs],
                latency_ms_by_stage={"mentions": round(latency, 3), "total": round(latency, 3)},
            )
        )
        return refs

    def graph_query(
        self, template: TemplateId, params: dict[str, Any], ctx: AccessContext
    ) -> GraphResult:
        result = self._graph.query(template, params, ctx)
        self._record(
            RetrievalEvent(
                query=template,
                mode=f"graph:{template}",
                filters=_jsonable(params),
                k=len(result.doc_ids),
                returned_doc_ids=list(result.doc_ids),
                scores=[round(p.score, 6) for p in result.paths],
                latency_ms_by_stage={"graph": round(result.latency_ms, 3)},
            )
        )
        return result

    # --- pipeline -------------------------------------------------------------------------

    def _rank(self, req: SearchRequest, ctx: AccessContext, *, unit: Unit) -> _Ranked:
        timer = StageTimer(self._clock)
        related_ids: list[str] | None = None
        if (rel := req.filters.related) is not None:
            with timer.stage("related"):  # needs Neo4j, so it is resolved here, not in filters
                params = RelatedDocsParams(
                    doc_id=rel.doc_id, link_types=rel.link_types, hops=rel.hops
                )
                related_ids = self._graph.related_docs(params, ctx).doc_ids
        where = compile_filters(req.filters, ctx, related_doc_ids=related_ids)
        vector = self._embed(req, timer)
        fetch = self._fetch_size(req)

        fts: list[ChunkScore] = []
        semantic: list[ChunkScore] = []
        if req.mode in ("fts", "hybrid"):
            with timer.stage("fts"):
                fts = self._repo.fts_chunks(req.query, where, fetch)
        if vector is not None and req.mode in ("semantic", "hybrid"):
            with timer.stage("semantic"):
                semantic = self._repo.semantic_chunks(vector, where, fetch)
        anchored: list[Anchored] = []
        if req.mode == "hybrid":
            with timer.stage("graph_anchor"):
                anchored = self._graph_anchored(req.query, ctx, where, vector)

        with timer.stage("fuse"):
            cands: Candidates = collect(fts, semantic, anchored, unit=unit)
            assign_scores(cands, req.mode)
        if req.graph_expand:
            with timer.stage("expand"):
                self._expand(cands, ctx, where, vector, unit=unit)
        hits = ordered(cands.hits.values())
        if req.rerank:
            with timer.stage("rerank"):
                hits = self._rerank(req.query, hits, where, req.k)
        with timer.stage("demote"):
            hits = self._demote(hits, where)
        total = len({h.doc_id for h in hits})
        return _Ranked(cut(hits, k=req.k, min_score=req.min_score), where, total, timer)

    def _graph_anchored(
        self,
        query: str,
        ctx: AccessContext,
        where: CompiledFilters,
        vector: Sequence[float] | None,
    ) -> list[Anchored]:
        """Third ranking signal: docs linked in the graph to the things the query names.

        Anchored docs still pass through SQL with the full compiled filters (ACL first) to pick
        their best chunk, so the graph can add candidates but never bypass a filter.
        The signal is optional: a graph failure is logged and the search continues without it.
        """
        try:
            refs = self._mentions.resolve(query, ctx)
            per_ref = [
                (ref.label, ref.confidence, paths)
                for ref in refs
                if (paths := self._anchor_paths(ref, ctx))
            ]
        except RetrievalError as exc:
            _log.warning("retrieval.graph_anchor_skipped", error=str(exc))
            return []
        ranking = merge_anchor_paths(per_ref)
        if not ranking:
            return []
        best = self._repo.best_chunks_for_docs([d for d, _, _ in ranking], where, vector=vector)
        by_doc = {c.doc_id: c for c in best}
        return [Anchored(by_doc[d], path, anchor) for d, path, anchor in ranking if d in by_doc]

    def _anchor_paths(self, ref: ResolvedRef, ctx: AccessContext) -> list[GraphPath]:
        match ref.kind:
            case "person":
                return self._graph.docs_by_person(DocsByPersonParams(person_id=ref.id), ctx).paths
            case "entity":
                params = DocsByEntityParams(entity_ids=[ref.id])
                return self._graph.docs_by_entity(params, ctx).paths
            case "container":
                return self._graph.docs_in_container(ref.id, ctx).paths
            case "document":
                related = self._graph.related_docs(RelatedDocsParams(doc_id=ref.id), ctx).paths
                return [GraphPath(doc_id=ref.id, path=ref.id, hops=0, score=1.0), *related]
            case _:
                return []

    def _visible_doc_ids(self, doc_ids: list[str], ctx: AccessContext) -> set[str]:
        return self._repo.visible_doc_ids(doc_ids, compile_filters(SearchFilters(), ctx))

    def _embed(self, req: SearchRequest, timer: StageTimer) -> list[float] | None:
        if req.mode == "fts":
            return None
        with timer.stage("embed"):
            return self._embedder.embed([req.query], kind="query")[0]

    @staticmethod
    def _fetch_size(req: SearchRequest) -> int:
        if req.rerank:
            return max(overfetch(req.k), rerank_pool_size(req.k))
        return overfetch(req.k)

    def _expand(
        self,
        cands: Candidates,
        ctx: AccessContext,
        where: CompiledFilters,
        vector: Sequence[float] | None,
        *,
        unit: Unit,
    ) -> None:
        """Top-5 seed docs -> neighbours within 2 hops (doc links + shared topics/entities).

        The walk ACL-checks every doc on every path; neighbours then pass the same SQL filters
        as the seeds before they can join the candidates.
        """
        seed_scores = dict(doc_scores(cands.hits.values()))
        seeds = ranked(seed_scores)[:EXPANSION_SEEDS]
        if not seeds:
            return
        try:
            reached = self._graph.walk(
                seeds, ctx, hops=EXPANSION_MAX_HOPS, link_types=ALL_LINK_TYPES, shared=True
            )
        except RetrievalError as exc:
            _log.warning("retrieval.graph_expand_skipped", error=str(exc))
            return
        reaches = [
            Reach(doc_id, p.nodes[0], p.hops, p.weight, format_path(p.nodes, p.rels))
            for doc_id, (p, _sub_type) in reached.items()
        ]
        scores = neighbour_scores(seed_scores, reaches)
        new_docs = [d for d in scores if d not in seed_scores]
        chunks = self._repo.best_chunks_for_docs(new_docs, where, vector=vector)
        add_neighbours(cands, scores, chunks, unit=unit)

    def _rerank(self, query: str, hits: list[Hit], where: CompiledFilters, k: int) -> list[Hit]:
        """Cross-encoder over the top max(3k, 30) chunks; final order = reranker score."""
        pool = hits[: rerank_pool_size(k)]
        rows = self._repo.chunk_rows([h.chunk_id for h in pool if h.chunk_id], where)
        scored = [h for h in pool if h.chunk_id is not None and h.chunk_id in rows]
        texts = [rows[h.chunk_id].text for h in scored if h.chunk_id is not None]
        for hit, score in zip(scored, self._reranker.score(query, texts), strict=True):
            hit.rerank = score
            hit.score = score
        return ordered(scored)

    def _demote(self, hits: list[Hit], where: CompiledFilters) -> list[Hit]:
        """(new)-[:SUPERSEDES]->(old) with both candidates: the old doc's hits x0.5."""
        doc_ids = {h.doc_id for h in hits}
        pairs = self._repo.supersedes_pairs(sorted(doc_ids), where)
        apply_demotion(hits, superseded_docs(pairs, doc_ids))
        return ordered(hits)

    # --- hydration ------------------------------------------------------------------------

    def _document_hits(self, req: SearchRequest, ranked: _Ranked) -> list[DocumentHit]:
        hits = ranked.hits
        docs = self._repo.doc_rows([h.doc_id for h in hits], ranked.where)
        chunk_ids = [h.chunk_id for h in hits if h.chunk_id]
        headlines: dict[str, str] = {}
        if req.mode in ("fts", "hybrid"):
            fts_chunks = [h.fts_chunk for h in hits if h.fts_chunk]
            headlines = self._repo.headlines(req.query, fts_chunks, ranked.where)
        rows = self._repo.chunk_rows(chunk_ids, ranked.where)
        out: list[DocumentHit] = []
        for hit in hits:
            doc = docs.get(hit.doc_id)
            if doc is None:  # filtered out by the hydration ACL re-check
                continue
            snippet = headlines.get(hit.fts_chunk or "", "")
            if not snippet and hit.chunk_id and hit.chunk_id in rows:
                snippet = snippet_from_text(rows[hit.chunk_id].text)
            out.append(_document_hit(doc, hit, snippet))
        return out

    def _chunk_hits(self, ranked: _Ranked) -> list[ChunkHit]:
        hits = ranked.hits
        rows = self._repo.chunk_rows([h.key for h in hits], ranked.where)
        docs = self._repo.doc_rows(sorted({h.doc_id for h in hits}), ranked.where)
        out: list[ChunkHit] = []
        for hit in hits:
            row = rows.get(hit.key)
            doc = docs.get(hit.doc_id)
            if row is None or doc is None:
                continue
            out.append(
                ChunkHit(
                    chunk_id=row.chunk_id,
                    doc_id=row.doc_id,
                    title=doc.title,
                    sub_type=doc.sub_type,
                    category=doc.category,
                    text=row.text,
                    section_path=row.section_path,
                    char_start=row.char_start,
                    char_end=row.char_end,
                    speakers=row.speakers,
                    event_at=row.event_at,
                    score=hit.score,
                    match=hit.match(),
                )
            )
        return out

    # --- telemetry ----------------------------------------------------------------

    def _record_simple(self, mode: str, query: str, doc_ids: Sequence[str], started: float) -> None:
        latency = round((self._clock() - started) * 1000.0, 3)
        self._record(
            RetrievalEvent(
                query=query,
                mode=mode,
                k=len(doc_ids),
                returned_doc_ids=list(doc_ids),
                latency_ms_by_stage={"sql": latency, "total": latency},
            )
        )

    def _emit(
        self,
        req: SearchRequest,
        doc_ids: Sequence[str],
        scores: Sequence[float],
        timer: StageTimer,
        latency_ms: float,
    ) -> None:
        stages = dict(timer.stages)
        stages["total"] = latency_ms
        self._record(
            RetrievalEvent(
                query=req.query,
                mode=req.mode,
                filters=req.filters.model_dump(mode="json", exclude_defaults=True),
                k=req.k,
                graph_expand=req.graph_expand,
                rerank=req.rerank,
                returned_doc_ids=list(doc_ids),
                scores=[round(s, 6) for s in scores],
                latency_ms_by_stage={k: round(v, 3) for k, v in stages.items()},
            )
        )


def _document_hit(doc: DocRow, hit: Hit, snippet: str) -> DocumentHit:
    return DocumentHit(
        doc_id=doc.doc_id,
        title=doc.title,
        sub_type=doc.sub_type,
        category=doc.category,
        source_system=doc.source_system,
        source_url=doc.source_url,
        format=doc.format,
        people=doc.people,
        event_at=doc.event_at,
        container=doc.container_id,
        topics=doc.topic_ids,
        entities=doc.entity_ids,
        snippet=snippet,
        score=hit.score,
        match=hit.match(),
    )


def _jsonable(params: dict[str, Any]) -> dict[str, Any]:
    """Telemetry-safe copy of template params (dates as ISO strings)."""
    out: dict[str, Any] = {}
    for key, value in params.items():
        out[key] = value.isoformat() if hasattr(value, "isoformat") else value
    return out
