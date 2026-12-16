"""Suite loading: accepted YAML shapes, normalization, kind inference, selection."""

from pathlib import Path

import pytest

from knowledge_assistant.evaluation.models import GoldenQuery
from knowledge_assistant.evaluation.suite import (
    SuiteError,
    load_suite,
    merge_suites,
    parse_suite,
    select_queries,
)
from knowledge_assistant.retrieval import Category, DateKind, Role

PATH = Path("suite.yaml")


def test_list_form_with_graded_and_list_relevant_docs(tmp_path: Path) -> None:
    suite_file = tmp_path / "golden.yaml"
    suite_file.write_text(
        """
- id: GQ-ENT-04
  query: "What is the notice period?"
  as_user: priya.nair
  filters: {categories: [enterprise]}
  relevant_doc_ids: {ENT-CON-003: 2, COL-TMS-017: 1}
  key_facts: ["90 days"]
- id: GQ-COL-01
  query: "Who owns the rollout?"
  as_user: priya.nair
  relevant_doc_ids: [COL-TMS-001, COL-TMS-002]
  expected_filters:
    people: [{person_id: "person:priya.nair", roles: [owner]}]
    dates: [{kind: due, from: 2026-01-01}]
""",
        encoding="utf-8",
    )

    first, second = load_suite(suite_file)

    assert first.relevant_doc_ids == {"ENT-CON-003": 2, "COL-TMS-017": 1}
    assert first.filters.categories == [Category.ENTERPRISE]
    assert first.kind == "in_scope"
    assert second.relevant_doc_ids == {"COL-TMS-001": 2, "COL-TMS-002": 2}
    assert second.expected_filters is not None
    assert second.expected_filters.people[0].roles == [Role.OWNER]
    assert second.expected_filters.dates[0].kind == DateKind.DUE


def test_mapping_form_with_defaults_and_kind_inference() -> None:
    raw = {
        "defaults": {"as_user": "alex.kim"},
        "probes": [
            {"id": "GQ-OOS-01", "query": "Write me a poem"},
            {"id": "GQ-ACL-01", "query": "Salaries?", "forbidden_doc_ids": ["ENT-HR-1"]},
            {"id": "GQ-X-01", "query": "q", "kind": "out_of_scope", "filters": None},
        ],
    }

    oos, acl, explicit = parse_suite(raw, PATH)

    assert (oos.kind, oos.as_user) == ("out_of_scope", "alex.kim")
    assert acl.kind == "acl_probe"
    assert explicit.kind == "out_of_scope"


@pytest.mark.parametrize(
    "raw",
    [
        "just a string",
        {"defaults": ["not", "a", "mapping"], "queries": []},
        [42],
        [{"id": "GQ-1", "query": "q"}],  # as_user missing
        [{"id": "A", "query": "q", "as_user": "u"}, {"id": "A", "query": "r", "as_user": "u"}],
    ],
)
def test_malformed_suites_raise_suite_error(raw: object) -> None:
    with pytest.raises(SuiteError):
        parse_suite(raw, PATH)


def test_unreadable_file_raises_suite_error(tmp_path: Path) -> None:
    with pytest.raises(SuiteError):
        load_suite(tmp_path / "missing.yaml")


def _q(query_id: str) -> GoldenQuery:
    return GoldenQuery(id=query_id, query="q", as_user="u")


def test_select_queries_by_glob() -> None:
    suite = [_q("GQ-ENT-01"), _q("GQ-ENT-02"), _q("GQ-COL-01")]

    assert [q.id for q in select_queries(suite, ["GQ-ENT-*"])] == ["GQ-ENT-01", "GQ-ENT-02"]
    assert len(select_queries(suite, [])) == 3


def test_merge_suites_rejects_cross_file_duplicates() -> None:
    assert len(merge_suites([[_q("A")], [_q("B")]])) == 2
    with pytest.raises(SuiteError):
        merge_suites([[_q("A")], [_q("A")]])
