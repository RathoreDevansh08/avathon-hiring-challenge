"""Retrieval orchestration (spec/SPEC-retrieval.md): filters -> signals -> fusion -> results.

`RetrievalService` holds the injected engine-backed repository, embedder and telemetry hooks.
All ranking rules are pure functions in `ranking.py` / `scoring.py`; this module only wires
stages together and times them.
"""

import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal
from uuid import UUID

from neo4j import Driver
from sqlalchemy import Engine

from knowledge_assistant.identity import AccessContext
from knowledge_assistant.platform import Embedder
from knowledge_assistant.retrieval.filters import CompiledFilters, compile_filters
from knowledge_assistant.retrieval.graph import GraphRunner, GraphTemplates
from knowledge_assistant.retrieval.models import (
    ChunkHit,
    ChunkResults,
    DocumentHit,
    DocumentResults,
    GraphResult,
    SearchRequest,
    TemplateId,
)
from knowledge_assistant.retrieval.ranking import (
    Anchored,
    Candidates,
    Hit,
    assign_scores,
    collect,
    cut,
    ordered,
)
from knowledge_assistant.retrieval.repository import (
    ChunkScore,
    DocRow,
    SearchRepository,
    snippet_from_text,
)
from knowledge_assistant.retrieval.scoring import overfetch
from knowledge_assistant.telemetry import RetrievalEvent

Recorder = Callable[[RetrievalEvent], None]
TraceIdSource = Callable[[], UUID | None]
Unit = Literal["doc", "chunk"]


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
        record: Recorder,
        trace_id: TraceIdSource,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._repo = repository
        self._graph = graph
        self._embedder = embedder
        self._record = record
        self._trace_id = trace_id
        self._clock = clock

    @classmethod
    def from_connections(
        cls,
        engine: Engine,
        driver: Driver,
        embedder: Embedder,
        *,
        record: Recorder,
        trace_id: TraceIdSource,
    ) -> "RetrievalService":
        return cls(
            SearchRepository(engine),
            GraphTemplates(GraphRunner(driver).run),
            embedder,
            record=record,
            trace_id=trace_id,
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
        where = compile_filters(req.filters, ctx)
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

        with timer.stage("fuse"):
            cands: Candidates = collect(fts, semantic, anchored, unit=unit)
            assign_scores(cands, req.mode)
            hits = ordered(cands.hits.values())
        total = len({h.doc_id for h in hits})
        return _Ranked(cut(hits, k=req.k, min_score=req.min_score), where, total, timer)

    def _embed(self, req: SearchRequest, timer: StageTimer) -> list[float] | None:
        if req.mode == "fts":
            return None
        with timer.stage("embed"):
            return self._embedder.embed([req.query], kind="query")[0]

    @staticmethod
    def _fetch_size(req: SearchRequest) -> int:
        return overfetch(req.k)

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

    # --- telemetry ------------------------------------------------------------------------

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
