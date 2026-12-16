"""Pure ranking rules: RRF, aggregation, decay, IDF topic weight, demotion, path strings."""

import math

import pytest

from knowledge_assistant.retrieval.scoring import (
    EDGE_WEIGHTS,
    RRF_K,
    SHARED_ENTITY,
    SHARED_TOPIC,
    cosine_similarity_from_distance,
    demote,
    demote_superseded,
    edge_weight,
    expansion_score,
    format_path,
    idf_topic_weight,
    is_supernode,
    max_by_key,
    overfetch,
    path_weight,
    ranked,
    reciprocal_rank_fusion,
    rerank_pool_size,
)


def test_rrf_single_ranking_preserves_order() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"]])
    assert [d for d, _ in fused] == ["a", "b", "c"]
    assert fused[0][1] == pytest.approx(1.0 / (RRF_K + 1))


def test_rrf_rewards_agreement_across_rankings() -> None:
    fused = dict(reciprocal_rank_fusion([["a", "b"], ["b", "c"]]))
    assert fused["b"] > fused["a"] > fused["c"]
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)


def test_rrf_is_deterministic_on_ties_and_ignores_duplicates() -> None:
    assert reciprocal_rank_fusion([["b"], ["a"]]) == reciprocal_rank_fusion([["a"], ["b"]])
    assert [d for d, _ in reciprocal_rank_fusion([["b"], ["a"]])] == ["a", "b"]
    fused = dict(reciprocal_rank_fusion([["a", "a", "b"]]))
    assert fused["b"] == pytest.approx(1 / 62)


def test_rrf_empty() -> None:
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[]]) == []


def test_max_by_key_aggregates_chunks_to_docs() -> None:
    assert max_by_key([("d1", 0.2), ("d2", 0.5), ("d1", 0.9)]) == {"d1": 0.9, "d2": 0.5}


def test_ranked_orders_by_score_then_key() -> None:
    assert ranked({"b": 1.0, "a": 1.0, "c": 2.0}) == ["c", "a", "b"]


def test_cosine_similarity_from_distance() -> None:
    assert cosine_similarity_from_distance(0.0) == 1.0
    assert cosine_similarity_from_distance(1.0) == 0.0


def test_idf_topic_weight_decreases_with_degree_and_is_capped() -> None:
    assert idf_topic_weight(0) == 1.0
    assert idf_topic_weight(1) == 1.0
    assert idf_topic_weight(2) == pytest.approx(1 / math.log(3))  # 1/log(3) < 1: not capped
    assert idf_topic_weight(40) == pytest.approx(1 / math.log(41))
    assert idf_topic_weight(40) < idf_topic_weight(5)


def test_edge_weights_match_the_spec() -> None:
    assert edge_weight("REFERENCES") == 1.0
    assert edge_weight("IMPLEMENTS") == 1.0
    assert edge_weight("DISCUSSES") == 0.9
    assert edge_weight("NEXT_IN_SERIES") == 0.9
    assert edge_weight(SHARED_ENTITY) == 0.8
    assert edge_weight("SIMILAR_TO") == 0.7
    assert edge_weight(SHARED_TOPIC, topic_degree=40) == pytest.approx(0.6 / math.log(41))
    assert set(EDGE_WEIGHTS) >= {"ATTACHED", "CLOSES", "FOLLOWS_UP", "IN_THREAD"}


def test_expansion_score_decays_by_half_per_hop() -> None:
    assert expansion_score(1.0, 1, 1.0) == 0.5
    assert expansion_score(0.8, 2, 0.9) == pytest.approx(0.8 * 0.25 * 0.9)
    assert path_weight([0.9, 0.8]) == pytest.approx(0.72)
    assert path_weight([]) == 1.0


def test_supernode_threshold() -> None:
    assert not is_supernode(50)
    assert is_supernode(51)
    assert not is_supernode(None)


def test_demote_halves_positive_and_lowers_negative_scores() -> None:
    assert demote(0.8) == 0.4
    assert demote(-2.0) == -4.0
    assert demote(0.0) == 0.0


def test_demote_superseded_only_when_both_are_candidates() -> None:
    scores = {"new": 1.0, "old": 0.9, "other": 0.5}
    out = demote_superseded(scores, [("new", "old"), ("absent", "other")])
    assert out == {"new": 1.0, "old": 0.45, "other": 0.5}
    # a doc superseded twice is demoted once
    twice = demote_superseded({"a": 1.0, "b": 1.0, "old": 0.8}, [("a", "old"), ("b", "old")])
    assert twice["old"] == 0.4


def test_pool_sizes() -> None:
    assert rerank_pool_size(5) == 30
    assert rerank_pool_size(20) == 60
    assert overfetch(10) == 40


def test_format_path_arrows_follow_relationship_direction() -> None:
    path = format_path(
        ["Voltix", "ENT-CON-003", "COL-TMS-017"], [("PARTY", False), ("DISCUSSES", False)]
    )
    assert path == "Voltix <- PARTY <- ENT-CON-003 <- DISCUSSES <- COL-TMS-017"
    assert format_path(["A", "B"], [("REFERENCES", True)]) == "A -> REFERENCES -> B"
    assert format_path(["A"], []) == "A"
    with pytest.raises(ValueError, match="n-1"):
        format_path(["A", "B"], [])
