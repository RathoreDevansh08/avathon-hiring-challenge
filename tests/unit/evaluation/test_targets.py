"""Target evaluation on the target variant."""

import pytest

from knowledge_assistant.evaluation.targets import Target, evaluate_targets, target_variant


def test_target_comparisons_and_missing_values() -> None:
    assert Target("mrr", ">=", 0.7).met(0.7)
    assert not Target("mrr", ">=", 0.7).met(0.69)
    assert Target("acl_violations", "<=", 0.0).met(0.0)
    assert not Target("acl_violations", "<=", 0.0).met(1.0)
    assert not Target("mrr", ">=", 0.7).met(None)


def test_target_variant_prefers_hybrid_graph() -> None:
    assert target_variant(["hybrid", "hybrid+graph"]) == "hybrid+graph"
    assert target_variant(["hybrid"]) == "hybrid"
    with pytest.raises(ValueError):
        target_variant([])


def test_evaluate_targets_uses_target_variant_only() -> None:
    met = evaluate_targets(
        {"hybrid": {"precision@5": 0.9}, "hybrid+graph": {"precision@5": 0.5, "mrr": 0.9}}
    )

    assert met["precision@5"] is False
    assert met["mrr"] is True
    assert met["faithfulness"] is False  # not measured


def test_evaluate_targets_with_no_metrics_fails_everything() -> None:
    assert not any(evaluate_targets({}).values())
