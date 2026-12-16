"""Candidate bookkeeping: signals -> hits at doc and chunk granularity -> scores."""

import pytest

from knowledge_assistant.retrieval.ranking import (
    Anchored,
    Hit,
    apply_demotion,
    assign_scores,
    collect,
    cut,
    doc_scores,
    ordered,
    superseded_docs,
)
from knowledge_assistant.retrieval.repository import ChunkScore, snippet_from_text

FTS = [ChunkScore("c1", "d1", 0.9), ChunkScore("c2", "d1", 0.3), ChunkScore("c3", "d2", 0.5)]
SEM = [ChunkScore("c2", "d1", 0.8), ChunkScore("c4", "d3", 0.7)]


def test_doc_unit_takes_the_max_chunk_per_signal() -> None:
    cands = collect(FTS, SEM, [], unit="doc")
    assert cands.fts_order == ["d1", "d2"]
    assert cands.sem_order == ["d1", "d3"]
    d1 = cands.hits["d1"]
    assert d1.fts_rank == 0.9
    assert d1.fts_chunk == "c1"
    assert d1.vector_sim == 0.8
    assert d1.chunk_id == "c2"  # semantic chunk preferred as representative


def test_chunk_unit_keeps_chunks_apart() -> None:
    cands = collect(FTS, SEM, [], unit="chunk")
    assert set(cands.hits) == {"c1", "c2", "c3", "c4"}
    assert cands.hits["c2"].fts_rank == 0.3
    assert cands.hits["c2"].vector_sim == 0.8


def test_single_mode_scores_use_the_raw_signal() -> None:
    cands = collect(FTS, SEM, [], unit="doc")
    assign_scores(cands, "fts")
    assert cands.hits["d1"].score == 0.9
    assert cands.hits["d3"].score == 0.0
    assign_scores(cands, "semantic")
    assert cands.hits["d3"].score == 0.7


def test_hybrid_is_rrf_over_all_signals_including_graph() -> None:
    anchored = [Anchored(ChunkScore("c9", "d9", 0.1), "Voltix <- PARTY <- d9", "Voltix")]
    cands = collect(FTS, SEM, anchored, unit="doc")
    assign_scores(cands, "hybrid")
    assert cands.hits["d1"].score == pytest.approx(2 / 61)
    assert cands.hits["d9"].score == pytest.approx(1 / 61)
    assert cands.hits["d9"].graph_anchor == "Voltix"
    assert cands.hits["d9"].chunk_id == "c9"
    assert [h.key for h in ordered(cands.hits.values())][0] == "d1"


def test_demotion_and_superseded_docs() -> None:
    hits = [Hit("a", "new", score=1.0), Hit("b", "old", score=0.8)]
    old = superseded_docs([("new", "old"), ("x", "new")], {"new", "old"})
    assert old == {"old"}
    apply_demotion(hits, old)
    assert hits[1].score == 0.4
    assert doc_scores(hits) == {"new": 1.0, "old": 0.4}


def test_cut_applies_min_score_then_k() -> None:
    hits = [Hit(str(i), "d", score=1.0 - i / 10) for i in range(5)]
    assert [h.key for h in cut(hits, k=2, min_score=None)] == ["0", "1"]
    assert [h.key for h in cut(hits, k=10, min_score=0.75)] == ["0", "1", "2"]


def test_match_info_mirrors_the_hit() -> None:
    hit = Hit("d1", "d1", fts_rank=0.2, vector_sim=0.5, graph_path="p", rerank=1.5)
    match = hit.match()
    assert (match.fts_rank, match.vector_sim, match.graph_path, match.rerank) == (
        0.2,
        0.5,
        "p",
        1.5,
    )


def test_snippet_from_text_cuts_at_word_boundary() -> None:
    assert snippet_from_text("short  text\n here") == "short text here"
    long = "word " * 100
    snippet = snippet_from_text(long, limit=20)
    assert snippet.endswith(" …")
    assert len(snippet) <= 22


def test_merge_anchor_paths_adds_scores_and_keeps_the_strongest_path() -> None:
    from knowledge_assistant.retrieval.models import GraphPath
    from knowledge_assistant.retrieval.ranking import merge_anchor_paths

    voltix = [GraphPath(doc_id="A", path="Voltix <- PARTY <- A", hops=1, score=1.0)]
    rahul = [
        GraphPath(doc_id="A", path="Rahul -> ATTENDED -> A", hops=1, score=0.5),
        GraphPath(doc_id="B", path="Rahul -> ATTENDED -> B", hops=1, score=0.9),
    ]
    merged = merge_anchor_paths([("Voltix", 1.0, voltix), ("Rahul", 0.9, rahul)])
    assert merged == [
        ("A", "Voltix <- PARTY <- A", "Voltix"),
        ("B", "Rahul -> ATTENDED -> B", "Rahul"),
    ]
    assert merge_anchor_paths([]) == []


def test_neighbour_scores_decay_from_their_seed() -> None:
    from knowledge_assistant.retrieval.ranking import Reach, neighbour_scores

    reached = [
        Reach("N", "S1", 1, 0.9, "S1 <- DISCUSSES <- N"),
        Reach("N", "S2", 2, 1.0, "S2 -> REFERENCES -> X -> REFERENCES -> N"),
        Reach("M", "UNKNOWN", 1, 1.0, "?"),
    ]
    scores = neighbour_scores({"S1": 1.0, "S2": 0.5}, reached)
    assert scores == {"N": (pytest.approx(0.45), "S1 <- DISCUSSES <- N")}


def test_add_neighbours_skips_existing_docs_and_unscored_chunks() -> None:
    from knowledge_assistant.retrieval.ranking import add_neighbours

    cands = collect(FTS, [], [], unit="doc")
    add_neighbours(
        cands,
        {"N": (0.3, "d1 <- DISCUSSES <- N"), "d1": (9.0, "x")},
        [ChunkScore("cn", "N", 0.0), ChunkScore("c1", "d1", 0.0), ChunkScore("cz", "Z", 0.0)],
        unit="doc",
    )
    assert cands.hits["N"].score == 0.3
    assert cands.hits["N"].chunk_id == "cn"
    assert cands.hits["N"].graph_path == "d1 <- DISCUSSES <- N"
    assert "Z" not in cands.hits
    assert cands.hits["d1"].fts_rank == 0.9
