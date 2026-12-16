"""Public API of the telemetry module (spec/SPEC-telemetry.md).

Recording must never raise into callers and must never block the request path: every
`record_*` builds a row and appends it to the process-wide buffered sink (see `sink.py`).
"""

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any, Literal, TypeVar
from uuid import UUID

import structlog

from knowledge_assistant.platform import LLMClient
from knowledge_assistant.telemetry.context import (
    FinishedSpan,
    current_span,
    open_span,
    traced_callable,
)
from knowledge_assistant.telemetry.instrumented import (
    InstrumentedLLMClient,
    enable_langsmith_if_configured,
)
from knowledge_assistant.telemetry.log_config import configure_logging as _configure_logging
from knowledge_assistant.telemetry.models import (
    AgentStepEvent,
    RetrievalEvent,
    ReviewAction,
    TraceContext,
)
from knowledge_assistant.telemetry.records import TelemetryRecord
from knowledge_assistant.telemetry.service import (
    agent_step_record,
    feedback_record,
    retrieval_record,
    trace_record,
)
from knowledge_assistant.telemetry.sink import TelemetrySink, get_sink

F = TypeVar("F", bound=Callable[..., Any])

__all__ = [
    "AgentStepEvent",
    "InstrumentedLLMClient",
    "RetrievalEvent",
    "ReviewAction",
    "TelemetrySink",
    "TraceContext",
    "configure_logging",
    "current_trace_id",
    "flush",
    "get_sink",
    "instrument",
    "record_agent_step",
    "record_feedback",
    "record_retrieval",
    "trace",
    "traced",
]

_log = structlog.get_logger(__name__)


def _emit(build: Callable[[], TelemetryRecord]) -> None:
    """Build a record and buffer it. Swallows (and logs) every error by design."""
    try:
        get_sink().emit(build())
    except Exception:
        _log.exception("telemetry_record_failed")


def _on_span_end(finished: FinishedSpan) -> None:
    if finished.span.parent_span_id is None:
        _emit(lambda: trace_record(finished))


@contextmanager
def trace(
    name: str,
    *,
    user_id: str | None = None,
    session_id: str | None = None,
    attrs: Mapping[str, Any] | None = None,
) -> Iterator[TraceContext]:
    """Open a trace (or a child span if one is active). Writes a `traces` row on exit."""
    with open_span(
        name, user_id=user_id, session_id=session_id, attrs=attrs, on_end=_on_span_end
    ) as span:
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
    trace_id = current_trace_id()
    _emit(lambda: retrieval_record(event, trace_id=trace_id, created_at=datetime.now(UTC)))


def record_agent_step(event: AgentStepEvent) -> None:
    trace_id = current_trace_id()
    _emit(lambda: agent_step_record(event, trace_id=trace_id, created_at=datetime.now(UTC)))


def record_feedback(
    trace_id: UUID, user_id: str, rating: Literal[-1, 1], comment: str = ""
) -> None:
    _emit(lambda: feedback_record(trace_id, user_id, rating, comment, created_at=datetime.now(UTC)))


def instrument(llm: LLMClient, *, module: str) -> LLMClient:
    """Wrap an LLM client so every model call is recorded in `telemetry.llm_calls`.

    Re-instrumenting an instrumented client re-wraps its inner client (no double counting).
    Also enables LangSmith tracing when `LANGSMITH_API_KEY` is configured.
    """
    enable_langsmith_if_configured()
    inner = llm.inner if isinstance(llm, InstrumentedLLMClient) else llm
    return InstrumentedLLMClient(inner, module=module, emit=_emit_record)


def _emit_record(record: TelemetryRecord) -> None:
    _emit(lambda: record)


def configure_logging(level: str = "INFO") -> None:
    """structlog JSON logging with trace_id/span_id/user_id/module on every line."""
    _configure_logging(level)


def flush(timeout_s: float = 5.0) -> None:
    """Block until buffered events are written (or the timeout passes)."""
    get_sink().flush(timeout_s)
