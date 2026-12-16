"""Graph templates with a recording fake runner: ACL params, fixed Cypher, BFS, paths."""

from collections.abc import Mapping
from datetime import UTC, date, datetime
from typing import Any
from uuid import UUID

import pytest

from knowledge_assistant.identity import AccessContext
from knowledge_assistant.ingestion import Role
from knowledge_assistant.retrieval import cypher
from knowledge_assistant.retrieval.graph import (
    SUPERNODE_DEGREE,
    GraphTemplates,
    path_from_record,
    rel_types_for_roles,
    role_for_relationship,
    to_native,
)

CTX = AccessContext(
    user_id=UUID(int=1),
    username="priya.nair",
    person_id="person:priya.nair",
    display_name="Priya Nair",
    team_ids=frozenset({"legal-procurement"}),
    access_item_ids=frozenset({"mtg-voltix-renewal", "sp-legal"}),
)
INJECTION = "x'}) DETACH DELETE n //"

ALL_QUERIES = {
    name: value
    for name, value in vars(cypher).items()
    if name.isupper()
    and not name.startswith("_")
    and isinstance(value, str)
    and "MATCH" in value
    and name != "ENTITY_SEEK"
}


class FakeRunner:
    def __init__(self, responses: Mapping[str, list[list[dict[str, Any]]]] | None = None) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._responses = {k: list(v) for k, v in (responses or {}).items()}

    def __call__(self, query: str, params: Mapping[str, Any]) -> list[dict[str, Any]]:
        self.calls.append((query, dict(params)))
        for name, value in ALL_QUERIES.items():
            if value == query and self._responses.get(name):
                return self._responses[name].pop(0)
        return []


def _templates(runner: FakeRunner) -> GraphTemplates:
    return GraphTemplates(runner)


TEMPLATE_PARAMS: dict[str, dict[str, Any]] = {
    "related_docs": {"doc_id": "ENT-CON-003", "hops": 2},
    "docs_by_entity": {"entity_ids": ["org:voltix"], "from": date(2026, 1, 1)},
    "docs_by_person": {"person_id": "person:rahul.mehta", "roles": ["attendee"]},
    "people_for": {"entity_id": "proj:atlas"},
    "decisions": {"entity_ids": ["proj:atlas"], "to": date(2026, 3, 31)},
    "action_items": {"owner": "person:priya.nair", "status": "open"},
    "thread_or_series": {"doc_id": "COL-MTG-012"},
    "timeline": {"entity_id": "org:voltix"},
    "version_chain": {"doc_id": "ENT-SOP-002"},
}


@pytest.mark.parametrize("template", sorted(TEMPLATE_PARAMS))
def test_every_template_binds_the_callers_acl(template: str) -> None:
    runner = FakeRunner()
    _templates(runner).query(template, TEMPLATE_PARAMS[template], CTX)
    assert runner.calls
    for query, params in runner.calls:
        assert params["acl"] == sorted(CTX.access_item_ids)
        assert "$acl" in query


@pytest.mark.parametrize("name", sorted(ALL_QUERIES))
def test_every_query_checks_acl_on_documents(name: str) -> None:
    query = ALL_QUERIES[name]
    assert "access_item_ids WHERE a IN $acl" in query
    assert "LIMIT" in query


@pytest.mark.parametrize(
    "name",
    sorted(n for n, q in ALL_QUERIES.items() if "(x:Decision)" in q or "(x:ActionItem)" in q),
)
def test_outcome_queries_check_acl_on_the_outcome_node(name: str) -> None:
    assert cypher.acl("x") in ALL_QUERIES[name]


def test_path_acl_is_the_data_model_predicate() -> None:
    assert cypher.PATH_ACL == (
        "all(n IN nodes(p) WHERE NOT (n:Document OR n:ActionItem OR n:Decision) "
        "OR any(a IN n.access_item_ids WHERE a IN $acl))"
    )
    for name in ("EXPAND_LINKS", "THREAD_OR_SERIES", "VERSION_CHAIN"):
        assert cypher.PATH_ACL in ALL_QUERIES[name]


def test_supernode_guard_runs_before_expanding_through_shared_nodes() -> None:
    q = cypher.EXPAND_SHARED
    assert q.index("degree <= $max_degree") < q.index("MATCH (x)<-")
    runner = FakeRunner()
    _templates(runner).walk(["D1"], CTX, hops=1, link_types=["REFERENCES"], shared=True)
    shared_calls = [p for q, p in runner.calls if q == cypher.EXPAND_SHARED]
    assert shared_calls[0]["max_degree"] == SUPERNODE_DEGREE == 50


def test_entity_lookups_seek_by_label_not_all_nodes() -> None:
    for label in cypher.ENTITY_LABELS:
        assert f"MATCH (e:{label}) WHERE e.entity_id IN $entity_ids" in cypher.ENTITY_SEEK
    assert "MATCH (e)" not in cypher.ENTITY_SEEK


def test_user_values_never_reach_the_query_text() -> None:
    runner = FakeRunner()
    t = _templates(runner)
    t.query("related_docs", {"doc_id": INJECTION}, CTX)
    t.query("docs_by_entity", {"entity_ids": [INJECTION]}, CTX)
    t.query("docs_by_person", {"person_id": INJECTION}, CTX)
    t.query("decisions", {"containers": [INJECTION]}, CTX)
    t.query("version_chain", {"doc_id": INJECTION}, CTX)
    for query, _ in runner.calls:
        assert INJECTION not in query
        assert query in ALL_QUERIES.values()


def test_invalid_params_are_rejected() -> None:
    t = _templates(FakeRunner())
    with pytest.raises(ValueError, match="invalid parameters"):
        t.query("related_docs", {"doc_id": "D", "hops": 4}, CTX)
    with pytest.raises(ValueError, match="invalid parameters"):
        t.query("docs_by_entity", {"entity_ids": [], "cypher": "MATCH (n) RETURN n"}, CTX)
    with pytest.raises(ValueError, match="exactly one"):
        t.query("people_for", {}, CTX)


def test_related_docs_walks_hop_by_hop_with_paths_and_decay() -> None:
    hop1 = [{"src": "SEED", "rel": "DISCUSSES", "forward": False, "dst": "A", "sub_type": "teams"}]
    hop2 = [
        {"src": "A", "rel": "REFERENCES", "forward": True, "dst": "B", "sub_type": "sop"},
        {"src": "A", "rel": "REFERENCES", "forward": True, "dst": "SEED", "sub_type": "contract"},
    ]
    runner = FakeRunner({"EXPAND_LINKS": [hop1, hop2]})
    result = _templates(runner).query("related_docs", {"doc_id": "SEED", "hops": 2}, CTX)
    assert result.doc_ids == ["A", "B"]
    a, b = result.paths
    assert a.path == "SEED <- DISCUSSES <- A"
    assert a.hops == 1
    assert a.score == pytest.approx(0.5 * 0.9)
    assert b.path == "SEED <- DISCUSSES <- A -> REFERENCES -> B"
    assert b.score == pytest.approx(0.25 * 0.9 * 1.0)
    frontiers = [p["frontier"] for q, p in runner.calls]
    assert frontiers == [["SEED"], ["A"]]  # hop 2 expands only from visible hop-1 docs
    assert all(p["per_hop"] > 0 and p["per_node"] > 0 for _, p in runner.calls)


def test_related_docs_filters_sub_types_on_results_only() -> None:
    hop1 = [
        {"src": "S", "rel": "IMPLEMENTS", "forward": False, "dst": "A", "sub_type": "github_pr"}
    ]
    runner = FakeRunner({"EXPAND_LINKS": [hop1]})
    t = _templates(runner)
    assert t.query("related_docs", {"doc_id": "S", "sub_types": ["sop"]}, CTX).doc_ids == []
    runner2 = FakeRunner({"EXPAND_LINKS": [hop1]})
    out = _templates(runner2).query(
        "related_docs",
        {"doc_id": "S", "sub_types": ["github_pr"], "link_types": ["IMPLEMENTS"]},
        CTX,
    )
    assert out.doc_ids == ["A"]
    assert runner2.calls[0][1]["link_types"] == ["IMPLEMENTS"]


def test_shared_topic_weight_is_idf_scaled() -> None:
    shared = [
        {
            "src": "S",
            "dst": "T",
            "sub_type": "report",
            "via": "HAS_TOPIC",
            "is_topic": True,
            "degree": 40,
            "through": "Outage handling",
        }
    ]
    runner = FakeRunner({"EXPAND_SHARED": [shared]})
    reached = _templates(runner).walk(["S"], CTX, hops=1, link_types=["REFERENCES"], shared=True)
    path, _ = reached["T"]
    assert path.weight < 0.6 * 0.3
    assert "HAS_TOPIC:Outage handling" in path.rels[0][0]


def test_docs_by_entity_paths_point_back_to_the_anchor() -> None:
    records = [
        {
            "doc_id": "ENT-CON-003",
            "title": "t",
            "sub_type": "contract",
            "event_at": None,
            "rel": "PARTY",
            "role": "counterparty",
            "anchor": "Voltix",
            "confidence": 1.0,
        },
        {
            "doc_id": "COL-TMS-017",
            "title": "t",
            "sub_type": "teams_thread",
            "event_at": None,
            "rel": "MENTIONS_ORG",
            "role": "",
            "anchor": "Voltix",
            "confidence": 1.0,
        },
    ]
    runner = FakeRunner({"DOCS_BY_ENTITY": [records]})
    out = _templates(runner).query("docs_by_entity", {"entity_ids": ["org:voltix"]}, CTX)
    assert out.doc_ids == ["ENT-CON-003", "COL-TMS-017"]
    assert out.paths[0].path == "Voltix <- PARTY <- ENT-CON-003"
    assert out.paths[1].score < out.paths[0].score  # mentions weigh less


def test_date_ranges_become_half_open_utc_bounds() -> None:
    runner = FakeRunner()
    _templates(runner).query(
        "docs_by_entity", {"entity_ids": ["e"], "from": "2026-01-01", "to": "2026-01-31"}, CTX
    )
    params = runner.calls[0][1]
    assert params["date_from"] == datetime(2026, 1, 1, tzinfo=UTC)
    assert params["date_to"] == datetime(2026, 2, 1, tzinfo=UTC)


def test_docs_by_person_maps_roles_to_relationships() -> None:
    runner = FakeRunner()
    _templates(runner).query(
        "docs_by_person", {"person_id": "person:x", "roles": ["attendee", "cc"]}, CTX
    )
    params = runner.calls[0][1]
    assert params["rel_types"] == ["ATTENDED", "SENT_TO"]
    assert params["sent_to_kinds"] == ["cc"]


def test_role_relationship_mapping_round_trips() -> None:
    for role in Role:
        rels, kinds = rel_types_for_roles([role])
        assert role_for_relationship(rels[0], kinds[0] if kinds else "") == str(role)
    all_rels, all_kinds = rel_types_for_roles([])
    assert set(all_rels) == set(cypher.PERSON_DOC_RELS)
    assert all_kinds == ["cc", "to"]


def test_people_for_rows_carry_roles_and_weights() -> None:
    records = [
        {
            "person_id": "person:rahul.mehta",
            "name": "Rahul Mehta",
            "rels": [["ATTENDED", ""], ["SENT_TO", "cc"]],
            "weight": 3,
            "doc_ids": ["D1", "D2"],
        }
    ]
    runner = FakeRunner({"PEOPLE_FOR_ENTITY": [records]})
    out = _templates(runner).query("people_for", {"entity_id": "proj:atlas"}, CTX)
    assert out.rows[0]["roles"] == ["attendee", "cc"]
    assert out.rows[0]["weight"] == 3
    assert out.doc_ids == ["D1", "D2"]


def test_decisions_and_action_items_pick_the_entity_variant() -> None:
    runner = FakeRunner()
    t = _templates(runner)
    t.query("decisions", {}, CTX)
    t.query("decisions", {"entity_ids": ["proj:atlas"]}, CTX)
    t.query("action_items", {}, CTX)
    t.query("action_items", {"entity_ids": ["proj:atlas"]}, CTX)
    assert [q for q, _ in runner.calls] == [
        cypher.DECISIONS,
        cypher.DECISIONS_BY_ENTITY,
        cypher.ACTION_ITEMS,
        cypher.ACTION_ITEMS_BY_ENTITY,
    ]


def test_thread_or_series_marks_prev_and_next() -> None:
    def rec(doc_id: str, hops: int) -> dict[str, Any]:
        return {
            "doc_id": doc_id,
            "title": doc_id,
            "sub_type": "meeting",
            "event_at": datetime(2026, 1, hops + 1, tzinfo=UTC),
            "via": "series",
            "hops": hops,
            "path_nodes": ["M2", doc_id] if doc_id != "M2" else ["M2"],
            "path_rels": [["NEXT_IN_SERIES", "M2"]] if doc_id != "M2" else [],
        }

    runner = FakeRunner({"THREAD_OR_SERIES": [[rec("M1", 1), rec("M2", 0), rec("M3", 1)]]})
    out = _templates(runner).query("thread_or_series", {"doc_id": "M2"}, CTX)
    anchor = out.rows[1]
    assert anchor["prev_doc_id"] == "M1"
    assert anchor["next_doc_id"] == "M3"
    assert [r["position"] for r in out.rows] == [-1, 0, 1]
    assert out.paths[2].path == "M2 -> NEXT_IN_SERIES -> M3"


def test_path_from_record_and_to_native() -> None:
    assert path_from_record(["A", "B"], [["SUPERSEDES", "B"]]) == "A <- SUPERSEDES <- B"
    assert path_from_record([], []) == ""

    class Temporal:
        def to_native(self) -> str:
            return "native"

    assert to_native([Temporal(), 1]) == ["native", 1]


def test_latency_is_recorded() -> None:
    out = _templates(FakeRunner()).query("version_chain", {"doc_id": "D"}, CTX)
    assert out.latency_ms >= 0.0
    assert out.template == "version_chain"
