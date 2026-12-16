"""Injected collaborators of the agent graph: LLM, reranker, retrieval tools, telemetry, clock.

Tests build an `AgentDeps` with `FakeLLM`, `FakeReranker` and stubbed retrieval functions;
`default_deps()` wires the real platform/retrieval/telemetry implementations.
"""

from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any, Literal, Protocol

from knowledge_assistant import retrieval, telemetry
from knowledge_assistant.identity import AccessContext
from knowledge_assistant.platform import LLMClient, Reranker, get_llm, get_reranker
from knowledge_assistant.retrieval import (
    ActionItemView,
    ChunkResults,
    DecisionView,
    GraphResult,
    ResolvedRef,
    SearchRequest,
    TemplateId,
)
from knowledge_assistant.telemetry import AgentStepEvent, TraceContext

TELEMETRY_MODULE = "agent_workflow"


class RetrieveChunksFn(Protocol):
    def __call__(self, req: SearchRequest, ctx: AccessContext) -> ChunkResults: ...


class ResolveMentionsFn(Protocol):
    def __call__(self, text: str, ctx: AccessContext) -> list[ResolvedRef]: ...


class GraphQueryFn(Protocol):
    def __call__(
        self, template: TemplateId, params: dict[str, Any], ctx: AccessContext
    ) -> GraphResult: ...


class ListActionItemsFn(Protocol):
    def __call__(
        self,
        ctx: AccessContext,
        *,
        owner: str | None = None,
        status: Literal["open", "done"] | None = None,
        due_from: date | None = None,
        due_to: date | None = None,
        entities: list[str] | None = None,
    ) -> list[ActionItemView]: ...


class ListDecisionsFn(Protocol):
    def __call__(
        self,
        ctx: AccessContext,
        *,
        entities: list[str] | None = None,
        date_from: date | None = None,
        date_to: date | None = None,
        containers: list[str] | None = None,
    ) -> list[DecisionView]: ...


class TraceOpener(Protocol):
    def __call__(
        self,
        name: str,
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        attrs: Mapping[str, Any] | None = None,
    ) -> AbstractContextManager[TraceContext]: ...


def _today() -> date:
    return datetime.now(UTC).date()


def _now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class AgentDeps:
    llm: LLMClient
    reranker: Reranker
    retrieve_chunks: RetrieveChunksFn
    resolve_mentions: ResolveMentionsFn
    graph_query: GraphQueryFn
    list_action_items: ListActionItemsFn
    list_decisions: ListDecisionsFn
    record_step: Callable[[AgentStepEvent], None]
    open_trace: TraceOpener
    today: Callable[[], date] = _today
    now: Callable[[], datetime] = _now


def default_deps() -> AgentDeps:
    """Real collaborators: the instrumented platform LLM, platform reranker, retrieval API."""
    return AgentDeps(
        llm=telemetry.instrument(get_llm(), module=TELEMETRY_MODULE),
        reranker=get_reranker(),
        retrieve_chunks=retrieval.retrieve_chunks,
        resolve_mentions=retrieval.resolve_mentions,
        graph_query=retrieval.graph_query,
        list_action_items=retrieval.list_action_items,
        list_decisions=retrieval.list_decisions,
        record_step=telemetry.record_agent_step,
        open_trace=telemetry.trace,
    )
