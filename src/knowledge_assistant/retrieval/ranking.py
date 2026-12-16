"""Pure candidate bookkeeping: signals -> hits -> scores, at doc or chunk granularity.

No I/O. The service feeds it ranked chunk lists from SQL (and graph-anchored docs) and gets
back scored `Hit`s; fusion, demotion and cut-off rules live here and in `scoring.py`.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from knowledge_assistant.retrieval.models import GraphPath, MatchInfo, SearchMode
from knowledge_assistant.retrieval.repository import ChunkScore
from knowledge_assistant.retrieval.scoring import demote, expansion_score, reciprocal_rank_fusion

Unit = Literal["doc", "chunk"]


@dataclass
class Hit:
    """One candidate: a document (unit=doc) or a chunk (unit=chunk)."""

    key: str
    doc_id: str
    score: float = 0.0
    fts_rank: float | None = None
    vector_sim: float | None = None
    graph_path: str | None = None
    graph_anchor: str | None = None
    rerank: float | None = None
    fts_chunk: str | None = None
    sem_chunk: str | None = None
    other_chunk: str | None = None

    @property
    def chunk_id(self) -> str | None:
        """The representative chunk: nearest by meaning, else best FTS match, else any."""
        return self.sem_chunk or self.fts_chunk or self.other_chunk

    def match(self) -> MatchInfo:
        return MatchInfo(
            fts_rank=self.fts_rank,
            vector_sim=self.vector_sim,
            graph_path=self.graph_path,
            graph_anchor=self.graph_anchor,
            rerank=self.rerank,
        )


@dataclass(frozen=True)
class Anchored:
    """A graph-anchored candidate, with the chunk that passed the SQL filters for it."""

    chunk: ChunkScore
    path: str
    anchor: str


@dataclass
class Candidates:
    hits: dict[str, Hit]
    fts_order: list[str]
    sem_order: list[str]
    graph_order: list[str]


def key_of(chunk: ChunkScore, unit: Unit) -> str:
    return chunk.chunk_id if unit == "chunk" else chunk.doc_id


def collect(
    fts: Sequence[ChunkScore],
    semantic: Sequence[ChunkScore],
    anchored: Sequence[Anchored],
    *,
    unit: Unit,
) -> Candidates:
    """Merge the signals; per doc (unit=doc) every signal keeps its best chunk (max)."""
    hits: dict[str, Hit] = {}
    fts_order: list[str] = []
    sem_order: list[str] = []
    graph_order: list[str] = []

    for c in sorted(fts, key=lambda c: (-c.score, c.chunk_id)):
        key = key_of(c, unit)
        hit = hits.setdefault(key, Hit(key=key, doc_id=c.doc_id))
        if hit.fts_rank is None or c.score > hit.fts_rank:
            hit.fts_rank, hit.fts_chunk = c.score, c.chunk_id
        if key not in fts_order:
            fts_order.append(key)

    for c in sorted(semantic, key=lambda c: (-c.score, c.chunk_id)):
        key = key_of(c, unit)
        hit = hits.setdefault(key, Hit(key=key, doc_id=c.doc_id))
        if hit.vector_sim is None or c.score > hit.vector_sim:
            hit.vector_sim, hit.sem_chunk = c.score, c.chunk_id
        if key not in sem_order:
            sem_order.append(key)

    for a in anchored:
        key = key_of(a.chunk, unit)
        hit = hits.setdefault(key, Hit(key=key, doc_id=a.chunk.doc_id))
        if hit.graph_path is None:
            hit.graph_path, hit.graph_anchor = a.path, a.anchor
        if hit.chunk_id is None:
            hit.other_chunk = a.chunk.chunk_id
        if key not in graph_order:
            graph_order.append(key)

    return Candidates(hits, fts_order, sem_order, graph_order)


def assign_scores(cands: Candidates, mode: SearchMode) -> None:
    """fts: ts_rank_cd; semantic: cosine similarity; hybrid: RRF (k=60) of every signal."""
    if mode == "fts":
        for hit in cands.hits.values():
            hit.score = hit.fts_rank or 0.0
        return
    if mode == "semantic":
        for hit in cands.hits.values():
            hit.score = hit.vector_sim or 0.0
        return
    rankings = [r for r in (cands.fts_order, cands.sem_order, cands.graph_order) if r]
    fused = dict(reciprocal_rank_fusion(rankings))
    for key, hit in cands.hits.items():
        hit.score = fused.get(key, 0.0)


def ordered(hits: Iterable[Hit]) -> list[Hit]:
    return sorted(hits, key=lambda h: (-h.score, h.key))


def apply_demotion(hits: Iterable[Hit], superseded: set[str]) -> None:
    """Demote every hit whose doc is superseded by another candidate (x0.5)."""
    for hit in hits:
        if hit.doc_id in superseded:
            hit.score = demote(hit.score)


def superseded_docs(pairs: Iterable[tuple[str, str]], doc_ids: set[str]) -> set[str]:
    """Old docs of `(new, old)` pairs where both are candidates."""
    return {old for new, old in pairs if new in doc_ids and old in doc_ids}


def cut(hits: Sequence[Hit], *, k: int, min_score: float | None) -> list[Hit]:
    kept = [h for h in hits if min_score is None or h.score >= min_score]
    return kept[:k]


def doc_scores(hits: Iterable[Hit]) -> Mapping[str, float]:
    """Doc -> best hit score (for picking expansion seeds at either granularity)."""
    best: dict[str, float] = {}
    for hit in hits:
        if hit.doc_id not in best or hit.score > best[hit.doc_id]:
            best[hit.doc_id] = hit.score
    return best


def merge_anchor_paths(
    per_ref: Sequence[tuple[str, float, Sequence[GraphPath]]],
) -> list[tuple[str, str, str]]:
    """Combine graph-anchored rankings from several resolved mentions into one ranking.

    `per_ref` holds `(anchor label, mention confidence, template paths)`. A doc linked to more
    named things ranks higher (scores add); it keeps the path of its strongest single link.
    Returns `(doc_id, path, anchor label)` best first.
    """
    total: dict[str, float] = {}
    strongest: dict[str, tuple[float, str, str]] = {}
    for label, confidence, paths in per_ref:
        for gp in paths:
            contribution = gp.score * confidence
            total[gp.doc_id] = total.get(gp.doc_id, 0.0) + contribution
            best = strongest.get(gp.doc_id)
            if best is None or contribution > best[0]:
                strongest[gp.doc_id] = (contribution, gp.path, label)
    order = sorted(total, key=lambda d: (-total[d], d))
    return [(d, strongest[d][1], strongest[d][2]) for d in order]


@dataclass(frozen=True)
class Reach:
    """A doc reached by graph expansion from `seed` over `hops` doc hops."""

    doc_id: str
    seed: str
    hops: int
    weight: float
    path: str


def neighbour_scores(
    seed_scores: Mapping[str, float], reached: Iterable[Reach]
) -> dict[str, tuple[float, str]]:
    """Neighbour score = seed score x 0.5^hops x edge weight; best path per neighbour."""
    out: dict[str, tuple[float, str]] = {}
    for r in reached:
        if r.seed not in seed_scores:
            continue
        score = expansion_score(seed_scores[r.seed], r.hops, r.weight)
        if r.doc_id not in out or score > out[r.doc_id][0]:
            out[r.doc_id] = (score, r.path)
    return out


def add_neighbours(
    cands: Candidates,
    scores: Mapping[str, tuple[float, str]],
    chunks: Iterable[ChunkScore],
    *,
    unit: Unit,
) -> None:
    """Add filter-passing neighbours (one chunk each) that are not candidates yet."""
    present = {h.doc_id for h in cands.hits.values()}
    for chunk in chunks:
        if chunk.doc_id in present or chunk.doc_id not in scores:
            continue
        score, path = scores[chunk.doc_id]
        key = key_of(chunk, unit)
        cands.hits[key] = Hit(
            key=key, doc_id=chunk.doc_id, score=score, graph_path=path, other_chunk=chunk.chunk_id
        )
