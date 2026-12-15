"""Public API of the telemetry module (spec/SPEC-telemetry.md). CONTRACT: stubs until implemented.

Recording must never raise into callers and must never block the request path.
"""

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any, Literal, TypeVar
from uuid import UUID

from pydantic import BaseModel, Field

from knowledge_assistant.platform import LLMClient
from knowledge_assistant.telemetry.context import current_span, open_span, traced_callable
from knowledge_assistant.telemetry.log_config import configure_logging as _configure_logging

F = TypeVar("F", bound=Callable[..., Any])

ReviewAction = Literal["auto", "approved", "edited", "rejected", "rewound"]


class TraceContext(BaseModel):
    trace_id: UUID
    span_id: UUID
    name: str


class RetrievalEvent(BaseModel):
    query: str
    mode: str
    filters: dict[str, Any] = Field(default_factory=dict)
    k: int
    graph_expand: bool = False
    rerank: bool = False
    returned_doc_ids: list[str] = Field(default_factory=list)
    scores: list[float] = Field(default_factory=list)
    latency_ms_by_stage: dict[str, float] = Field(default_factory=dict)


class AgentStepEvent(BaseModel):
    thread_id: str
    checkpoint_id: str | None = None
    node: str
    category: str | None = None
    hyperparams: dict[str, Any] = Field(default_factory=dict)
    input_summary: dict[str, Any] = Field(default_factory=dict)
    output_summary: dict[str, Any] = Field(default_factory=dict)
    review_action: ReviewAction = "auto"
    latency_ms: float = 0.0


@contextmanager
def trace(
    name: str,
    *,
    user_id: str | None = None,
    session_id: str | None = None,
    attrs: Mapping[str, Any] | None = None,
) -> Iterator[TraceContext]:
    """Open a trace (or a child span if one is active). Writes a `traces` row on exit."""
    with open_span(name, user_id=user_id, session_id=session_id, attrs=attrs) as span:
        yield TraceContext(trace_id=span.trace_id, span_id=span.span_id, name=span.name)


def traced(name: str) -> Callable[[F], F]:
    """Decorator form of `trace` for functions (sync or async)."""

    def decorate(func: F) -> F:
        return traced_callable(name, trace, func)

    return decorate


def current_trace_id() -> UUID | None:
    span = current_span()
    return span.trace_id if span else None


def record_retrieval(event: RetrievalEvent) -> None:
    raise NotImplementedError("contract stub: implemented by the telemetry module")


def record_agent_step(event: AgentStepEvent) -> None:
    raise NotImplementedError("contract stub: implemented by the telemetry module")


def record_feedback(
    trace_id: UUID, user_id: str, rating: Literal[-1, 1], comment: str = ""
) -> None:
    raise NotImplementedError("contract stub: implemented by the telemetry module")


def instrument(llm: LLMClient, *, module: str) -> LLMClient:
    """Wrap an LLM client so every model call is recorded in `telemetry.llm_calls`."""
    raise NotImplementedError("contract stub: implemented by the telemetry module")


def configure_logging(level: str = "INFO") -> None:
    """structlog JSON logging with trace_id/span_id/user_id/module on every line."""
    _configure_logging(level)


def flush(timeout_s: float = 5.0) -> None:
    """Block until buffered events are written (or the timeout passes)."""
    raise NotImplementedError("contract stub: implemented by the telemetry module")
