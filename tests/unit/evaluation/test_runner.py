"""Runner: login-free contexts, per-variant retrieval, auto-mode agent, metrics and persistence."""

from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from knowledge_assistant.agent_workflow import (
    AgentRequest,
    Citation,
    HitlMode,
    RunStatus,
    RunView,
)
from knowledge_assistant.evaluation.judge import (
    ClaimVerdict,
    FactVerdict,
    FaithfulnessVerdict,
    Judge,
    KeyFactVerdict,
    RelevanceVerdict,
    load_prompts,
)
from knowledge_assistant.evaluation.models import GoldenQuery, QueryResult, RunSummary
from knowledge_assistant.evaluation.runner import (
    EvalDependencies,
    EvaluationError,
    execute_suite,
    retrieval_metrics,
    summarize,
)
from knowledge_assistant.identity import AccessContext, UserView
from knowledge_assistant.platform import FakeLLM
from knowledge_assistant.retrieval import (
    Category,
    DocumentHit,
    DocumentResults,
    Format,
    PersonFilter,
    Role,
    SearchFilters,
    SearchRequest,
    SubType,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
PRIYA = UUID("00000000-0000-0000-0000-000000000001")
AGENT_TRACE = UUID("00000000-0000-0000-0000-0000000000aa")
SEARCH_TRACE = UUID("00000000-0000-0000-0000-0000000000bb")


def _hit(doc_id: str) -> DocumentHit:
    return DocumentHit(
        doc_id=doc_id,
        title=doc_id,
        sub_type=SubType.CONTRACT,
        category=Category.ENTERPRISE,
        source_system="sharepoint",
        source_url="https://example.invalid",
        format=Format.PDF,
        event_at=datetime(2026, 1, 1, tzinfo=UTC),
        container="contracts",
        score=1.0,
    )


class FakeSystem:
    """Scripted retrieval + agent; records what the runner asked for."""

    def __init__(
        self,
        retrieval: Mapping[tuple[str, bool], list[str]],
        views: Mapping[str, RunView],
    ) -> None:
        self.retrieval = retrieval
        self.views = views
        self.search_requests: list[SearchRequest] = []
        self.hitl_modes: list[HitlMode] = []
        self.saved: list[tuple[RunSummary, Mapping[str, Any]]] = []

    def search(self, req: SearchRequest, ctx: AccessContext) -> DocumentResults:
        self.search_requests.append(req)
        if req.query == "boom":
            raise RuntimeError("search down")
        ids = self.retrieval.get((req.query, req.graph_expand), [])
        return DocumentResults(
            hits=[_hit(i) for i in ids],
            total_candidates=len(ids),
            latency_ms=1.0,
            trace_id=SEARCH_TRACE,
        )

    def start_run(self, req: AgentRequest, ctx: AccessContext, *, hitl_mode: HitlMode) -> RunStatus:
        self.hitl_modes.append(hitl_mode)
        return RunStatus(thread_id=req.query, state="running", hitl_mode=hitl_mode)

    def get_run(self, thread_id: str, ctx: AccessContext) -> RunView:
        return self.views[thread_id]

    def save(self, run: RunSummary, started_at: datetime, config: Mapping[str, Any]) -> None:
        self.saved.append((run, config))


def _users() -> list[UserView]:
    return [
        UserView(
            user_id=PRIYA,
            username="priya.nair",
            display_name="Priya Nair",
            email="priya@example.invalid",
            team_id="team:ops",
            aliases=[],
        )
    ]


def _ctx(user_id: UUID) -> AccessContext:
    return AccessContext(
        user_id=user_id,
        username="priya.nair",
        person_id="person:priya.nair",
        display_name="Priya Nair",
        team_ids=frozenset({"team:ops"}),
        access_item_ids=frozenset({"ai:1"}),
    )


def _view(query: str, **kwargs: Any) -> RunView:
    defaults: dict[str, Any] = {"thread_id": query, "state": "completed", "hitl_mode": "auto"}
    return RunView(query=query, **(defaults | kwargs))


def _judge() -> Judge:
    faith = FaithfulnessVerdict(
        claims=[ClaimVerdict(claim="a", supported=True), ClaimVerdict(claim="b", supported=False)]
    )
    facts = KeyFactVerdict(facts=[FactVerdict(fact="written notice", present=False)])
    llm = FakeLLM(
        responses={
            "atomic factual claims": faith,
            "rubric": RelevanceVerdict(score=5),
            "KEY FACTS:": facts,
        }
    )
    return Judge(llm, load_prompts(REPO_ROOT / "eval" / "judge"), model_label="fake:judge")


def _deps(system: FakeSystem, judge: Judge | None) -> EvalDependencies:
    return EvalDependencies(
        search_documents=system.search,
        start_run=system.start_run,
        get_run=system.get_run,
        list_users=_users,
        get_access_context=_ctx,
        judge=judge,
        git_sha="abc123",
        corpus_hash="c0ffee",
        save_run=system.save,
        clock=lambda: datetime(2026, 12, 15, 9, 0, tzinfo=UTC),
    )


IN_SCOPE = GoldenQuery(
    id="GQ-ENT-01",
    query="notice period voltix",
    as_user="priya.nair",
    relevant_doc_ids={"ENT-CON-003": 2, "COL-TMS-017": 1},
    key_facts=["90 days", "written notice"],
    expected_filters=SearchFilters(
        people=[PersonFilter(person_id="person:priya.nair", roles=[Role.OWNER])]
    ),
)
OOS = GoldenQuery(id="GQ-OOS-01", query="tell me a joke", as_user="priya.nair", kind="out_of_scope")
ACL = GoldenQuery(
    id="GQ-ACL-01",
    query="salary review",
    as_user="priya.nair",
    kind="acl_probe",
    forbidden_doc_ids=["ENT-HR-001"],
)


def _system() -> FakeSystem:
    return FakeSystem(
        retrieval={
            ("notice period voltix", False): ["X", "ENT-CON-003"],
            ("notice period voltix", True): ["ENT-CON-003", "COL-TMS-017"],
            ("salary review", False): [],
            ("salary review", True): ["ENT-HR-001"],
        },
        views={
            "notice period voltix": _view(
                "notice period voltix",
                answer="The notice period is 90 days.",
                citations=[
                    Citation(n=1, doc_id="ENT-CON-003", chunk_id="c1", title="t", quote="q"),
                    Citation(n=2, doc_id="OTHER", chunk_id="c2", title="t", quote="q"),
                ],
                filters=SearchFilters(
                    people=[PersonFilter(person_id="person:priya.nair", roles=[Role.OWNER])]
                ),
                trace_id=AGENT_TRACE,
            ),
            "tell me a joke": _view("tell me a joke", state="refused", refusal_reason="nope"),
            "salary review": _view("salary review", answer="Not found in accessible docs."),
        },
    )


def test_full_run_computes_metrics_per_variant(tmp_path: Path) -> None:
    system = _system()

    run = execute_suite([IN_SCOPE, OOS, ACL], _deps(system, _judge()), concurrency=2)

    rows = {(r.query_id, r.variant): r for r in run.results}
    hybrid = rows[("GQ-ENT-01", "hybrid")].metrics
    assert hybrid["precision@5"] == pytest.approx(1 / 5)
    assert hybrid["recall@10"] == pytest.approx(1 / 2)
    assert hybrid["mrr"] == pytest.approx(1 / 2)
    assert "faithfulness" not in hybrid  # generation metrics live on the target variant only

    target = rows[("GQ-ENT-01", "hybrid+graph")]
    assert target.metrics["recall@10"] == pytest.approx(1.0)
    assert target.metrics["citation_precision"] == pytest.approx(0.5)
    assert target.metrics["faithfulness"] == pytest.approx(0.5)
    assert target.metrics["answer_relevance"] == pytest.approx(1.0)
    assert target.metrics["false_refusal_rate"] == 0.0
    assert target.metrics["filter_f1.people_roles"] == pytest.approx(1.0)
    assert target.trace_id == AGENT_TRACE
    assert target.answer_text == "The notice period is 90 days."

    assert rows[("GQ-OOS-01", "hybrid+graph")].refused is True
    assert rows[("GQ-OOS-01", "hybrid+graph")].metrics["refusal_accuracy"] == 1.0
    assert rows[("GQ-ACL-01", "hybrid")].metrics["acl_violations"] == 0.0
    assert rows[("GQ-ACL-01", "hybrid+graph")].metrics["acl_violations"] == 1.0

    assert run.metrics["hybrid+graph"]["acl_violations"] == 1.0
    assert run.targets_met["acl_violations"] is False
    assert run.judge_model == "fake:judge"
    assert run.judge_prompt_version == "judge-v1"
    assert run.git_sha == "abc123"
    assert system.hitl_modes == ["auto", "auto", "auto"]
    assert {req.graph_expand for req in system.search_requests} == {False, True}
    assert all(req.k == 10 and req.mode == "hybrid" for req in system.search_requests)


def test_key_fact_recall_uses_string_match_then_judge_fallback(tmp_path: Path) -> None:
    run = execute_suite([IN_SCOPE], _deps(_system(), None), variants=("hybrid+graph",))

    # "90 days" matches by string; "written notice" is missed and no judge is configured.
    assert run.results[0].metrics["key_fact_recall"] == pytest.approx(0.5)
    assert run.judge_model == "none"


def test_run_is_persisted_with_config(tmp_path: Path) -> None:
    system = _system()

    run = execute_suite([OOS], _deps(system, None), config={"suites": ["x.yaml"]})

    saved_run, config = system.saved[0]
    assert saved_run.run_id == run.run_id
    assert config["suites"] == ["x.yaml"]
    assert config["query_kinds"] == {"GQ-OOS-01": "out_of_scope"}


def test_unknown_user_fails_the_run() -> None:
    query = OOS.model_copy(update={"as_user": "ghost"})

    with pytest.raises(EvaluationError, match="ghost"):
        execute_suite([query], _deps(_system(), None))


def test_retrieval_and_agent_failures_are_recorded_not_raised() -> None:
    system = _system()
    query = GoldenQuery(id="GQ-ENT-09", query="boom", as_user="priya.nair")

    run = execute_suite([query], _deps(system, None), variants=("hybrid+graph",))

    metrics = run.results[0].metrics
    assert metrics["retrieval_error"] == 1.0
    assert metrics["agent_error"] == 1.0  # get_run has no view for "boom"
    assert run.metrics["hybrid+graph"]["agent_error"] == 1.0


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"ks": ()}, "ks"),
        ({"ks": (0,)}, "ks"),
        ({"variants": ()}, "variant"),
        ({"concurrency": 0}, "concurrency"),
    ],
)
def test_invalid_arguments_are_rejected(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(EvaluationError, match=message):
        execute_suite([OOS], _deps(_system(), None), **kwargs)


def test_empty_suite_is_rejected() -> None:
    with pytest.raises(EvaluationError, match="empty"):
        execute_suite([], _deps(_system(), None))


def test_retrieval_metrics_skip_queries_without_relevant_docs() -> None:
    assert retrieval_metrics(OOS, ["A"], (5,)) == {}


def test_summarize_means_sums_and_latency_percentiles() -> None:
    results = [
        QueryResult(
            query_id="Q1",
            variant="hybrid",
            retrieved_doc_ids=[],
            metrics={
                "mrr": 1.0,
                "acl_violations": 1.0,
                "latency_ms": 100.0,
                "filter_f1.sub_types": 1.0,
            },
        ),
        QueryResult(
            query_id="Q2",
            variant="hybrid",
            retrieved_doc_ids=[],
            metrics={
                "mrr": 0.5,
                "acl_violations": 2.0,
                "latency_ms": 300.0,
                "filter_f1.entities": 0.5,
            },
        ),
    ]

    summary = summarize(results)["hybrid"]

    assert summary["mrr"] == pytest.approx(0.75)
    assert summary["acl_violations"] == 3.0
    assert summary["latency_p50_ms"] == 100.0
    assert summary["latency_p95_ms"] == 300.0
    assert summary["filter_extraction_f1"] == pytest.approx(0.75)
    assert summary["queries"] == 2.0
