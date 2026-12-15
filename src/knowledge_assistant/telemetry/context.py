"""Trace/span propagation through `contextvars`.

A root span starts a new `trace_id`; nested spans inherit it and point at their parent through
`parent_span_id`. Only root spans are persisted (one `traces` row per user action); child spans
exist to attribute logs and LLM calls to the step that made them.
"""

import functools
import inspect
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal, cast
from uuid import UUID, uuid4

SpanStatus = Literal["ok", "error"]


@dataclass(frozen=True)
class Span:
    trace_id: UUID
    span_id: UUID
    parent_span_id: UUID | None
    name: str
    user_id: str | None
    session_id: str | None
    attrs: Mapping[str, Any] = field(default_factory=dict)

    @property
    def module(self) -> str:
        """The first dotted segment of the span name: `retrieval.search` -> `retrieval`."""
        return self.name.split(".", 1)[0]


@dataclass(frozen=True)
class FinishedSpan:
    span: Span
    started_at: datetime
    ended_at: datetime
    duration_ms: float
    status: SpanStatus
    error: str | None


SpanEndHook = Callable[[FinishedSpan], None]

_current_span: ContextVar[Span | None] = ContextVar("telemetry_current_span", default=None)


def current_span() -> Span | None:
    return _current_span.get()


@contextmanager
def open_span(
    name: str,
    *,
    user_id: str | None = None,
    session_id: str | None = None,
    attrs: Mapping[str, Any] | None = None,
    on_end: SpanEndHook | None = None,
) -> Iterator[Span]:
    """Activate a span for the duration of the block; `on_end` is called after it closes.

    `on_end` must not raise; callers pass a hook that swallows its own errors.
    """
    parent = _current_span.get()
    span = Span(
        trace_id=parent.trace_id if parent else uuid4(),
        span_id=uuid4(),
        parent_span_id=parent.span_id if parent else None,
        name=name,
        user_id=user_id if user_id is not None else (parent.user_id if parent else None),
        session_id=(
            session_id if session_id is not None else (parent.session_id if parent else None)
        ),
        attrs=dict(attrs or {}),
    )
    token = _current_span.set(span)
    started_at = datetime.now(UTC)
    started = time.perf_counter()
    status: SpanStatus = "ok"
    error: str | None = None
    try:
        yield span
    except BaseException as exc:
        status = "error"
        error = type(exc).__name__
        raise
    finally:
        _current_span.reset(token)
        if on_end is not None:
            on_end(
                FinishedSpan(
                    span=span,
                    started_at=started_at,
                    ended_at=datetime.now(UTC),
                    duration_ms=(time.perf_counter() - started) * 1000,
                    status=status,
                    error=error,
                )
            )


def traced_callable[F: Callable[..., Any]](
    name: str, open_: Callable[[str], AbstractContextManager[Any]], func: F
) -> F:
    """Wrap `func` (sync or async) so each call runs inside `open_(name)`."""
    if inspect.iscoroutinefunction(func):

        @functools.wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            with open_(name):
                return await func(*args, **kwargs)

        return cast(F, async_wrapper)

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with open_(name):
            return func(*args, **kwargs)

    return cast(F, wrapper)
