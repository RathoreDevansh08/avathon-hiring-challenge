"""T7.5: category agents — filtered retrieval, bounded graph tools, evidence-only findings."""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from knowledge_assistant.agent_workflow.category_agents import (
    MAX_GRAPH_CALLS,
    CategoryAgent,
    ExtractedFinding,
    ExtractedFindings,
    plan_graph_calls,
    to_findings,
)
from knowledge_assistant.agent_workflow.configs import clamp_config
from knowledge_assistant.agent_workflow.deps import AgentDeps
from knowledge_assistant.agent_workflow.models import Finding
from knowledge_assistant.agent_workflow.state import AgentState, ChunkRef
from knowledge_assistant.identity import AccessContext
from knowledge_assistant.platform import FakeLLM
from knowledge_assistant.retrieval import (
    Category,
    DecisionView,
    GraphResult,
    RelatedFilter,
    SearchFilters,
)


def _state(ctx: AccessContext, **update: Any) -> AgentState:
    base = AgentState(
        thread_id="t",
        user=ctx,
        query="notice period",
        rewritten_query="Voltix contract notice period",
        question_shape="lookup",
        categories=[Category.ENTERPRISE],
        configs={Category.ENTERPRISE: clamp_config(Category.ENTERPRISE, None)},
    )
    return base.model_copy(update=update)


def _extract_llm(*findings: ExtractedFinding) -> FakeLLM:
    return FakeLLM({"Evidence:\n": ExtractedFindings(findings=list(findings))})


def test_retrieves_with_filters_and_category_and_config(
    ctx: AccessContext, make_deps: Callable[..., AgentDeps], retrieval: Any
) -> None:
    llm = _extract_llm(ExtractedFinding(claim="90 days", chunk_refs=["c1"], confidence=0.8))
    state = _state(ctx, filters=SearchFilters(entities=["org:voltix"]))

    result = CategoryAgent(make_deps(llm=llm), Category.ENTERPRISE)(state)

    request = retrieval.requests[0]
    assert request.filters.categories == [Category.ENTERPRISE]
    assert request.filters.entities == ["org:voltix"]
    assert (request.k, request.graph_expand, request.mode) == (6, False, "hybrid")
    evidence: list[ChunkRef] = result.update["evidence"][Category.ENTERPRISE]
    assert {c.category for c in evidence} == {Category.ENTERPRISE}
    findings: list[Finding] = result.update["findings"][Category.ENTERPRISE]
    assert findings[0].chunk_ids == [evidence[0].chunk_id]
    assert llm.calls[0].temperature == 0.0  # enterprise config


def test_lookup_questions_make_no_graph_calls(
    ctx: AccessContext, make_deps: Callable[..., AgentDeps], retrieval: Any
) -> None:
    CategoryAgent(make_deps(llm=_extract_llm()), Category.ENTERPRISE)(_state(ctx))

    assert retrieval.graph_calls == []
    assert retrieval.tool_calls == []


def test_relational_questions_use_at_most_three_tools_and_join_their_docs(
    ctx: AccessContext, make_deps: Callable[..., AgentDeps], retrieval: Any
) -> None:
    retrieval.decisions = [
        DecisionView(
            id="dec-1",
            doc_id="ENT-CON-003",
            doc_title="Voltix master agreement",
            text="Renew for one year",
            decided_at=datetime(2026, 3, 1, tzinfo=UTC),
        )
    ]
    retrieval.graph_results = {
        "related_docs": GraphResult(template="related_docs", doc_ids=["ENT-CON-003"])
    }
    llm = _extract_llm(ExtractedFinding(claim="Renewal decided", graph_refs=["g1"], confidence=0.7))
    state = _state(
        ctx,
        question_shape="relational",
        relational_intents=["decisions", "action_items", "related", "people", "timeline"],
        filters=SearchFilters(
            entities=["org:voltix"], related=RelatedFilter(doc_id="ENT-CON-003", hops=2)
        ),
    )

    result = CategoryAgent(make_deps(llm=llm), Category.ENTERPRISE)(state)

    assert len(retrieval.tool_calls) + len(retrieval.graph_calls) == MAX_GRAPH_CALLS
    assert retrieval.graph_calls == [("related_docs", {"doc_id": "ENT-CON-003", "hops": 2})]
    assert retrieval.requests[-1].filters.doc_ids == ["ENT-CON-003"]  # docs join the context
    findings: list[Finding] = result.update["findings"][Category.ENTERPRISE]
    assert findings[0].graph_evidence[0].startswith("Decision on 2026-03-01")


def test_plan_graph_calls_skips_tools_without_required_ids() -> None:
    assert plan_graph_calls(["people", "timeline", "related"], SearchFilters()) == []
    assert plan_graph_calls([], SearchFilters(entities=["org:voltix"])) == ["decisions"]


def test_findings_without_valid_evidence_are_dropped() -> None:
    chunk = ChunkRef(chunk_id="ch-1", doc_id="D", title="T", category=Category.ENTERPRISE, text="x")
    extracted = ExtractedFindings(
        findings=[
            ExtractedFinding(claim="supported", chunk_refs=["c1", "[c1]"], confidence=2.0),
            ExtractedFinding(claim="made up", chunk_refs=["c7"]),
            ExtractedFinding(claim="no refs"),
        ]
    )

    findings = to_findings(extracted, Category.ENTERPRISE, [chunk], [])

    assert [(f.claim, f.chunk_ids, f.confidence) for f in findings] == [
        ("supported", ["ch-1"], 1.0)
    ]


def test_no_evidence_means_no_llm_call(
    ctx: AccessContext, make_deps: Callable[..., AgentDeps], retrieval: Any
) -> None:
    retrieval.chunks = []
    llm = _extract_llm()

    result = CategoryAgent(make_deps(llm=llm), Category.ENTERPRISE)(_state(ctx))

    assert result.update["findings"] == {Category.ENTERPRISE: []}
    assert llm.calls == []
