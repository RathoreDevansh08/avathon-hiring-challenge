"""T7.1: state reducers, checkpoint serialization and graph wiring (with stub node impls)."""

from collections.abc import Callable
from datetime import UTC, datetime

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END
from langgraph.types import Command

from knowledge_assistant.agent_workflow.checkpoint import checkpoint_serializer, libpq_conninfo
from knowledge_assistant.agent_workflow.deps import AgentDeps
from knowledge_assistant.agent_workflow.graph import (
    MAX_GRAPH_STEPS,
    NodeImpls,
    build_graph,
    fan_out_categories,
    run_config,
)
from knowledge_assistant.agent_workflow.models import CategoryConfig, Finding
from knowledge_assistant.agent_workflow.state import (
    AgentState,
    NodeResult,
    StepRecord,
    merge_by_category,
    merge_steps,
)
from knowledge_assistant.identity import AccessContext
from knowledge_assistant.retrieval import Category, DateFilter, DateKind, SearchFilters


def _step(step_id: str, summary: str = "s") -> StepRecord:
    return StepRecord(
        step_id=step_id,
        node="guardrail",
        started_at=datetime(2026, 12, 15, tzinfo=UTC),
        latency_ms=1.0,
        summary=summary,
    )


def _config(category: Category) -> CategoryConfig:
    return CategoryConfig(
        category=category,
        temperature=0.0,
        k=6,
        rerank_threshold=0.0,
        graph_expand=False,
        answer_style="x",
    )


def test_merge_steps_appends_new_and_replaces_existing_in_place() -> None:
    merged = merge_steps([_step("a"), _step("b")], [_step("a", "reviewed"), _step("c")])

    assert [s.step_id for s in merged] == ["a", "b", "c"]
    assert merged[0].summary == "reviewed"


def test_merge_by_category_combines_parallel_writes() -> None:
    finding = Finding(category=Category.ENTERPRISE, claim="x", confidence=1.0)

    merged = merge_by_category({Category.ENTERPRISE: [finding]}, {Category.KNOWLEDGE: []})

    assert set(merged) == {Category.ENTERPRISE, Category.KNOWLEDGE}


def test_checkpoint_serializer_round_trips_agent_state(ctx: AccessContext) -> None:
    state = AgentState(
        thread_id="t1",
        user=ctx,
        query="q",
        filters=SearchFilters(dates=[DateFilter(kind=DateKind.EXPIRY, to=None)]),
        categories=[Category.ENTERPRISE],
        configs={Category.ENTERPRISE: _config(Category.ENTERPRISE)},
        steps=[_step("a")],
    )
    serde = checkpoint_serializer()

    restored = serde.loads_typed(serde.dumps_typed(state))

    assert AgentState.model_validate(restored) == state


def test_libpq_conninfo_drops_the_sqlalchemy_driver() -> None:
    assert libpq_conninfo("postgresql+psycopg://ka@localhost:5433/ka") == (
        "postgresql://ka@localhost:5433/ka"
    )


def test_run_config_bounds_graph_steps() -> None:
    assert run_config("t1")["recursion_limit"] == MAX_GRAPH_STEPS == 25


def test_fan_out_sends_one_task_per_configured_category(ctx: AccessContext) -> None:
    state = AgentState(
        thread_id="t",
        user=ctx,
        query="q",
        categories=[Category.ENTERPRISE, Category.KNOWLEDGE],
        configs={c: _config(c) for c in (Category.ENTERPRISE, Category.KNOWLEDGE)},
    )

    sends = fan_out_categories(state)

    assert sorted(s.node for s in sends) == ["enterprise_agent", "knowledge_agent"]


def _stub_impls(verdict: str = "in_scope") -> NodeImpls:
    def result(**update: object) -> Callable[[AgentState], NodeResult]:
        return lambda state: NodeResult(update=dict(update), summary="ok")

    def agent(category: Category) -> Callable[[AgentState], NodeResult]:
        return lambda state: NodeResult(update={"findings": {category: []}}, summary=str(category))

    def passthrough(goto: str) -> Callable[[AgentState], Command[str]]:
        def review(state: AgentState) -> Command[str]:
            return Command(goto=goto, update={"status": "completed"} if goto == END else {})

        return review

    return NodeImpls(
        guardrail=result(guardrail_verdict=verdict),
        refuse=result(status="refused", refusal_reason="no"),
        understand_query=result(categories=[Category.ENTERPRISE, Category.KNOWLEDGE]),
        select_configs=result(
            configs={c: _config(c) for c in (Category.ENTERPRISE, Category.KNOWLEDGE)}
        ),
        category_agent=agent,
        merge_rerank=result(),
        synthesize=result(draft_answer="answer"),
        verify=lambda state: NodeResult(update={}, summary="ok", goto="review_answer"),
        review_plan=passthrough("select_configs"),
        review_sources=passthrough("synthesize"),
        review_answer=passthrough(END),
    )


def test_graph_runs_every_node_in_order_and_records_steps(
    ctx: AccessContext, make_deps: Callable[..., AgentDeps], recorded_steps: list[object]
) -> None:
    graph = build_graph(make_deps(), _stub_impls(), InMemorySaver())

    graph.invoke(AgentState(thread_id="t1", user=ctx, query="q"), run_config("t1"))

    state = AgentState.model_validate(graph.get_state(run_config("t1")).values)
    nodes = [s.node for s in state.steps]
    assert nodes[:3] == ["guardrail", "understand_query", "select_configs"]
    assert sorted(nodes[3:5]) == ["enterprise_agent", "knowledge_agent"]
    assert nodes[5:] == ["merge_rerank", "synthesize", "verify"]
    assert state.status == "completed"
    assert set(state.findings) == {Category.ENTERPRISE, Category.KNOWLEDGE}
    assert len(recorded_steps) == len(nodes)


def test_out_of_scope_goes_to_refuse_and_ends(
    ctx: AccessContext, make_deps: Callable[..., AgentDeps]
) -> None:
    graph = build_graph(make_deps(), _stub_impls(verdict="out_of_scope"), InMemorySaver())

    graph.invoke(AgentState(thread_id="t2", user=ctx, query="q"), run_config("t2"))

    snapshot = graph.get_state(run_config("t2"))
    state = AgentState.model_validate(snapshot.values)
    assert [s.node for s in state.steps] == ["guardrail", "refuse"]
    assert state.status == "refused"
    assert snapshot.next == ()
