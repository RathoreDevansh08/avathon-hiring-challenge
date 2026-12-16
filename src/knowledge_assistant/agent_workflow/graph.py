"""LangGraph wiring (SPEC-agent-workflow "Graph").

START → guardrail ─(out of scope)→ refuse → END
                └→ understand_query → review_plan ⏸ → select_configs ─Send→ {category agents}
                   → merge_rerank → review_sources ⏸ → synthesize → verify (≤1 revision)
                   → review_answer ⏸ → END

Every step node is wrapped so it appends a `StepRecord` to the state and records an
`agent_steps` telemetry event. Review nodes are plain graph nodes (not steps): they attach the
review action to the step they reviewed.
"""

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Protocol
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, Send

from knowledge_assistant.agent_workflow.deps import AgentDeps
from knowledge_assistant.agent_workflow.models import NodeName
from knowledge_assistant.agent_workflow.state import AgentState, NodeResult, StepRecord
from knowledge_assistant.retrieval import Category
from knowledge_assistant.telemetry import AgentStepEvent

MAX_GRAPH_STEPS = 25

CATEGORY_NODES: dict[Category, NodeName] = {
    Category.COLLABORATION: "collaboration_agent",
    Category.ENTERPRISE: "enterprise_agent",
    Category.KNOWLEDGE: "knowledge_agent",
}
REVIEW_PLAN = "review_plan"
REVIEW_SOURCES = "review_sources"
REVIEW_ANSWER = "review_answer"

NodeImpl = Callable[[AgentState], NodeResult]


class ReviewImpl(Protocol):
    def __call__(self, state: AgentState) -> Command[str]: ...


class StepFn(Protocol):
    def __call__(self, state: AgentState) -> dict[str, Any] | Command[str]: ...


AgentGraph = CompiledStateGraph[AgentState, None, AgentState, AgentState]


@dataclass(frozen=True)
class NodeImpls:
    guardrail: NodeImpl
    refuse: NodeImpl
    understand_query: NodeImpl
    select_configs: NodeImpl
    category_agent: Callable[[Category], NodeImpl]
    merge_rerank: NodeImpl
    synthesize: NodeImpl
    verify: NodeImpl
    review_plan: ReviewImpl
    review_sources: ReviewImpl
    review_answer: ReviewImpl


def _input_summary(state: AgentState) -> dict[str, Any]:
    """Counts and labels only: no query text or document bodies go to telemetry."""
    return {
        "categories": [str(c) for c in state.categories],
        "question_shape": state.question_shape,
        "merged_chunks": len(state.merged_chunks),
        "revision_count": state.revision_count,
    }


def step_node(
    name: NodeName,
    impl: NodeImpl,
    deps: AgentDeps,
    *,
    category: Category | None = None,
) -> StepFn:
    """Run `impl`, append its StepRecord and record the agent_steps event."""

    def run(state: AgentState) -> dict[str, Any] | Command[str]:
        started_at = deps.now()
        started = perf_counter()
        result = impl(state)
        latency_ms = (perf_counter() - started) * 1000
        record = StepRecord(
            step_id=uuid4().hex,
            node=name,
            category=category,
            started_at=started_at,
            latency_ms=latency_ms,
            summary=result.summary,
            output=result.output,
            hyperparams=result.hyperparams,
        )
        deps.record_step(
            AgentStepEvent(
                thread_id=state.thread_id,
                node=name,
                category=str(category) if category else None,
                hyperparams=result.hyperparams,
                input_summary=_input_summary(state),
                output_summary=result.output,
                latency_ms=latency_ms,
            )
        )
        update = {**result.update, "steps": [record]}
        if result.goto is not None:
            return Command(update=update, goto=result.goto)
        return update

    return run


def route_after_guardrail(state: AgentState) -> str:
    return "understand_query" if state.guardrail_verdict == "in_scope" else "refuse"


def fan_out_categories(state: AgentState) -> list[Send]:
    """One `Send` per selected category; the agents run in the same super-step (in parallel)."""
    categories = [c for c in state.categories if c in state.configs] or list(state.configs)
    return [Send(CATEGORY_NODES[c], state) for c in categories]


def build_graph(
    deps: AgentDeps, impls: NodeImpls, checkpointer: BaseCheckpointSaver[Any]
) -> AgentGraph:
    builder = StateGraph(AgentState)
    builder.add_node("guardrail", step_node("guardrail", impls.guardrail, deps))
    builder.add_node("refuse", step_node("refuse", impls.refuse, deps))
    builder.add_node(
        "understand_query", step_node("understand_query", impls.understand_query, deps)
    )
    builder.add_node(
        REVIEW_PLAN, impls.review_plan, destinations=("understand_query", "select_configs")
    )
    builder.add_node("select_configs", step_node("select_configs", impls.select_configs, deps))
    for category, node in CATEGORY_NODES.items():
        builder.add_node(
            node, step_node(node, impls.category_agent(category), deps, category=category)
        )
        builder.add_edge(node, "merge_rerank")
    builder.add_node("merge_rerank", step_node("merge_rerank", impls.merge_rerank, deps))
    builder.add_node(
        REVIEW_SOURCES, impls.review_sources, destinations=("select_configs", "synthesize")
    )
    builder.add_node("synthesize", step_node("synthesize", impls.synthesize, deps))
    builder.add_node(
        "verify",
        step_node("verify", impls.verify, deps),
        destinations=("synthesize", REVIEW_ANSWER),
    )
    builder.add_node(REVIEW_ANSWER, impls.review_answer, destinations=("synthesize", END))

    builder.add_edge(START, "guardrail")
    builder.add_conditional_edges(
        "guardrail", route_after_guardrail, ["understand_query", "refuse"]
    )
    builder.add_edge("refuse", END)
    builder.add_edge("understand_query", REVIEW_PLAN)
    builder.add_conditional_edges(
        "select_configs", fan_out_categories, list(CATEGORY_NODES.values())
    )
    builder.add_edge("merge_rerank", REVIEW_SOURCES)
    builder.add_edge("synthesize", "verify")
    return builder.compile(checkpointer=checkpointer)


def run_config(thread_id: str) -> RunnableConfig:
    """Invocation config: the thread plus the hard step bound (no unbounded agent loops)."""
    return RunnableConfig(configurable={"thread_id": thread_id}, recursion_limit=MAX_GRAPH_STEPS)
