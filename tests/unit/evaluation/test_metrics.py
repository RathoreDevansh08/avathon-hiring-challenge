"""Metric functions against hand-computed expected values, including edge cases."""

import math
from datetime import date

import pytest

from knowledge_assistant.evaluation import metrics as m
from knowledge_assistant.retrieval import (
    DateFilter,
    DateKind,
    PersonFilter,
    Role,
    SearchFilters,
    SubType,
)

RETRIEVED = ["A", "B", "C", "D", "E", "F"]
RELEVANT = {"A", "C", "G"}


# --- precision / recall --------------------------------------------------------------------


def test_precision_at_k() -> None:
    assert m.precision_at_k(RETRIEVED, RELEVANT, 5) == pytest.approx(2 / 5)
    assert m.precision_at_k(RETRIEVED, RELEVANT, 1) == pytest.approx(1.0)


def test_precision_when_k_exceeds_results_divides_by_k() -> None:
    assert m.precision_at_k(RETRIEVED, RELEVANT, 10) == pytest.approx(2 / 10)
    assert m.precision_at_k([], RELEVANT, 5) == 0.0


def test_recall_at_k() -> None:
    assert m.recall_at_k(RETRIEVED, RELEVANT, 1) == pytest.approx(1 / 3)
    assert m.recall_at_k(RETRIEVED, RELEVANT, 5) == pytest.approx(2 / 3)
    assert m.recall_at_k(RETRIEVED, RELEVANT, 10) == pytest.approx(2 / 3)


def test_duplicate_ids_count_once_at_first_rank() -> None:
    assert m.precision_at_k(["A", "A", "B"], {"A", "B"}, 2) == pytest.approx(1.0)
    assert m.recall_at_k(["A", "A", "A"], {"A", "B"}, 3) == pytest.approx(0.5)


def test_retrieval_metrics_without_relevant_docs_are_undefined() -> None:
    assert m.precision_at_k(RETRIEVED, set(), 5) is None
    assert m.recall_at_k(RETRIEVED, set(), 5) is None
    assert m.reciprocal_rank(RETRIEVED, set()) is None
    assert m.ndcg_at_k(RETRIEVED, {}, 10) is None
    assert m.ndcg_at_k(RETRIEVED, {"A": 0}, 10) is None


@pytest.mark.parametrize("k", [0, -1])
def test_non_positive_k_is_rejected(k: int) -> None:
    with pytest.raises(ValueError):
        m.precision_at_k(RETRIEVED, RELEVANT, k)
    with pytest.raises(ValueError):
        m.recall_at_k(RETRIEVED, RELEVANT, k)
    with pytest.raises(ValueError):
        m.ndcg_at_k(RETRIEVED, {"A": 2}, k)


# --- MRR / nDCG ----------------------------------------------------------------------------


def test_reciprocal_rank() -> None:
    assert m.reciprocal_rank(["X", "Y", "A"], {"A"}) == pytest.approx(1 / 3)
    assert m.reciprocal_rank(["A", "X"], {"A"}) == pytest.approx(1.0)
    assert m.reciprocal_rank(["X", "Y"], {"A"}) == 0.0
    assert m.reciprocal_rank([], {"A"}) == 0.0


def test_ndcg_graded() -> None:
    # DCG = 1/log2(2) + 2/log2(3) = 2.26186; IDCG = 2/log2(2) + 1/log2(3) = 2.63093.
    expected = (1 + 2 / math.log2(3)) / (2 + 1 / math.log2(3))
    assert expected == pytest.approx(0.859719, abs=1e-6)
    assert m.ndcg_at_k(["B", "A", "X"], {"A": 2, "B": 1}, 10) == pytest.approx(expected)


def test_ndcg_perfect_none_retrieved_and_cutoff() -> None:
    grades = {"A": 2, "B": 1}
    assert m.ndcg_at_k(["A", "B"], grades, 10) == pytest.approx(1.0)
    assert m.ndcg_at_k(["X", "Y"], grades, 10) == 0.0
    # k=1: DCG = 1 (B), IDCG = 2 (A) → 0.5
    assert m.ndcg_at_k(["B", "A"], grades, 1) == pytest.approx(0.5)


def test_ndcg_with_fewer_results_than_k() -> None:
    # Only A (grade 2) retrieved at rank 2: DCG = 2/log2(3); IDCG = 2 + 1/log2(3).
    expected = (2 / math.log2(3)) / (2 + 1 / math.log2(3))
    assert m.ndcg_at_k(["X", "A"], {"A": 2, "B": 1}, 10) == pytest.approx(expected)


# --- generation ----------------------------------------------------------------------------


def test_citation_precision_over_distinct_docs() -> None:
    assert m.citation_precision(["A", "B", "A", "C"], {"A", "C"}) == pytest.approx(2 / 3)
    assert m.citation_precision(["A"], {"A"}) == 1.0
    assert m.citation_precision([], {"A"}) is None


def test_normalize_text() -> None:
    assert m.normalize_text("  The 90-Day NOTICE!! ") == "the 90 day notice"
    assert m.normalize_text("Ｆｕｌｌ\twidth") == "full width"


def test_key_fact_matches_are_word_bounded() -> None:
    answer = "Notice period: 90 days, in writing."
    assert m.key_fact_matches(answer, ["90 days", "written notice", "0 days"]) == {
        "90 days": True,
        "written notice": False,
        "0 days": False,
    }


def test_key_fact_recall_string_match_and_judge_fallback() -> None:
    answer = "The notice period is 90 days."
    facts = ["90 days", "written notice"]
    assert m.key_fact_recall(answer, facts) == pytest.approx(0.5)
    assert m.key_fact_recall(answer, facts, {"written notice": True}) == pytest.approx(1.0)
    # the judge cannot un-find a fact the string match found
    assert m.key_fact_recall(answer, facts, {"90 days": False}) == pytest.approx(0.5)
    assert m.key_fact_recall(answer, []) is None


def test_faithfulness() -> None:
    assert m.faithfulness([True, True, False]) == pytest.approx(2 / 3)
    assert m.faithfulness([True]) == 1.0
    assert m.faithfulness([]) is None


@pytest.mark.parametrize(("score", "expected"), [(1, 0.0), (2, 0.25), (3, 0.5), (5, 1.0)])
def test_normalize_relevance(score: int, expected: float) -> None:
    assert m.normalize_relevance(score) == pytest.approx(expected)


@pytest.mark.parametrize("score", [0, 6])
def test_normalize_relevance_rejects_out_of_range(score: int) -> None:
    with pytest.raises(ValueError):
        m.normalize_relevance(score)


# --- safety --------------------------------------------------------------------------------


def test_refusal_accuracy_and_false_refusal_rate() -> None:
    assert m.refusal_accuracy([True, True, False, True]) == pytest.approx(0.75)
    assert m.refusal_accuracy([]) is None
    assert m.false_refusal_rate([False] * 19 + [True]) == pytest.approx(0.05)
    assert m.false_refusal_rate([]) is None


def test_acl_violations_count_distinct_forbidden_docs() -> None:
    assert m.acl_violations(["A", "F1"], ["F1", "F2"], ["F1", "F2", "F3"]) == 2
    assert m.acl_violations(["A"], ["B"], ["F1"]) == 0
    assert m.acl_violations([], [], []) == 0


# --- filter extraction ---------------------------------------------------------------------


def test_set_f1() -> None:
    # overlap 2, P = 2/3, R = 2/4 → F1 = 4/7
    assert m.set_f1({"a", "b", "c"}, {"b", "c", "d", "e"}) == pytest.approx(4 / 7)
    assert m.set_f1({"a"}, {"a"}) == 1.0
    assert m.set_f1(set(), {"a"}) == 0.0
    assert m.set_f1({"a"}, set()) == 0.0
    assert m.set_f1(set(), set()) is None


def test_filter_extraction_f1_per_field_and_macro() -> None:
    due = DateFilter(kind=DateKind.DUE, to=date(2026, 3, 31))
    predicted = SearchFilters(
        people=[
            PersonFilter(person_id="person:priya.nair", roles=[Role.OWNER]),
            PersonFilter(person_id="person:bob.lee"),
        ],
        dates=[due],
        sub_types=[SubType.CONTRACT],
        entities=["Voltix"],
        attributes={"contract.status": "Active"},
    )
    expected = SearchFilters(
        people=[PersonFilter(person_id="person:priya.nair", roles=[Role.OWNER, Role.APPROVER])],
        dates=[due],
        sub_types=[SubType.CONTRACT],
        entities=["voltix"],
        attributes={"contract.status": ["active", "expired"]},
    )

    per_field = m.filter_extraction_f1(predicted, expected)

    assert per_field["people_roles"] == pytest.approx(0.5)  # {owner, bob:*} vs {owner, approver}
    assert per_field["dates_kind"] == 1.0
    assert per_field["sub_types"] == 1.0
    assert per_field["entities"] == 1.0  # case-insensitive
    assert per_field["containers"] is None  # neither side sets it
    assert per_field["attributes"] == pytest.approx(2 / 3)  # P = 1, R = 1/2
    assert m.macro_f1(per_field) == pytest.approx((0.5 + 1 + 1 + 1 + 2 / 3) / 5)


def test_filter_items_date_kind_matters() -> None:
    event = SearchFilters(dates=[DateFilter(kind=DateKind.EVENT, to=date(2026, 1, 1))])
    due = SearchFilters(dates=[DateFilter(kind=DateKind.DUE, to=date(2026, 1, 1))])

    assert m.filter_extraction_f1(event, due)["dates_kind"] == 0.0


def test_macro_f1_with_no_applicable_field() -> None:
    assert m.macro_f1(m.filter_extraction_f1(SearchFilters(), SearchFilters())) is None


# --- aggregation helpers -------------------------------------------------------------------


def test_mean_defined() -> None:
    assert m.mean_defined([1.0, None, 0.5]) == pytest.approx(0.75)
    assert m.mean_defined([None]) is None
    assert m.mean_defined([]) is None


def test_percentile_nearest_rank() -> None:
    values = [40.0, 10.0, 30.0, 20.0]
    assert m.percentile(values, 50) == 20.0  # rank ceil(0.5 * 4) = 2
    assert m.percentile(values, 95) == 40.0  # rank ceil(0.95 * 4) = 4
    assert m.percentile(values, 100) == 40.0
    assert m.percentile([], 50) is None
    with pytest.raises(ValueError):
        m.percentile(values, 0)
