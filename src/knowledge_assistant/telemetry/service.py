"""Pure builders that turn events into `TelemetryRecord`s. No I/O."""

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from knowledge_assistant.telemetry.context import FinishedSpan, Span
from knowledge_assistant.telemetry.models import AgentStepEvent, RetrievalEvent
from knowledge_assistant.telemetry.records import TelemetryRecord


def jsonable(value: Any) -> Any:
    """A JSON-safe copy of `value` (unknown types become strings) for jsonb columns."""
    return json.loads(json.dumps(value, default=str))


def trace_record(finished: FinishedSpan) -> TelemetryRecord:
    span = finished.span
    attrs = dict(span.attrs)
    attrs["duration_ms"] = round(finished.duration_ms, 3)
    if finished.error is not None:
        attrs["error"] = finished.error
    return TelemetryRecord(
        "traces",
        {
            "trace_id": span.trace_id,
            "name": span.name,
            "user_id": span.user_id,
            "session_id": span.session_id,
            "started_at": finished.started_at,
            "ended_at": finished.ended_at,
            "status": finished.status,
            "attrs": jsonable(attrs),
        },
    )


def retrieval_record(
    event: RetrievalEvent, *, trace_id: UUID | None, created_at: datetime
) -> TelemetryRecord:
    return TelemetryRecord(
        "retrieval_events",
        {
            "trace_id": trace_id,
            "query": event.query,
            "mode": event.mode,
            "filters": jsonable(event.filters),
            "k": event.k,
            "graph_expand": event.graph_expand,
            "rerank": event.rerank,
            "returned_doc_ids": list(event.returned_doc_ids),
            "scores": list(event.scores),
            "latency_ms_by_stage": jsonable(event.latency_ms_by_stage),
            "created_at": created_at,
        },
    )


def agent_step_record(
    event: AgentStepEvent, *, trace_id: UUID | None, created_at: datetime
) -> TelemetryRecord:
    return TelemetryRecord(
        "agent_steps",
        {
            "trace_id": trace_id,
            "thread_id": event.thread_id,
            "checkpoint_id": event.checkpoint_id,
            "node": event.node,
            "category": event.category,
            "hyperparams": jsonable(event.hyperparams),
            "input_summary": jsonable(event.input_summary),
            "output_summary": jsonable(event.output_summary),
            "review_action": event.review_action,
            "latency_ms": event.latency_ms,
            "created_at": created_at,
        },
    )


def feedback_record(
    trace_id: UUID,
    user_id: str,
    rating: Literal[-1, 1],
    comment: str,
    *,
    created_at: datetime,
) -> TelemetryRecord:
    if rating not in (-1, 1):
        raise ValueError(f"rating must be -1 or 1, got {rating!r}")
    return TelemetryRecord(
        "feedback",
        {
            "trace_id": trace_id,
            "user_id": user_id,
            "rating": rating,
            "comment": comment,
            "created_at": created_at,
        },
    )


ERROR_TEXT_LIMIT = 500


def prompt_hash(messages: Sequence[tuple[str, str]], json_schema: Mapping[str, Any] | None) -> str:
    """Stable SHA-256 over (role, content) pairs and the requested schema."""
    payload = json.dumps(
        {"messages": [list(m) for m in messages], "schema": json_schema},
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def render_prompt(messages: Sequence[tuple[str, str]]) -> str:
    return json.dumps([{"role": r, "content": c} for r, c in messages], ensure_ascii=False)


def error_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:ERROR_TEXT_LIMIT]


@dataclass(frozen=True)
class LLMCallFacts:
    """Everything known about one model call, independent of how it was made."""

    module: str
    provider: str
    model: str
    tier: str
    temperature: float
    max_tokens: int
    input_tokens: int
    output_tokens: int
    latency_ms: float
    prompt_hash: str
    prompt_text: str | None
    response_text: str | None
    error: str | None = None


def llm_call_record(
    facts: LLMCallFacts,
    *,
    span: Span | None,
    store_prompts: bool,
    created_at: datetime,
) -> TelemetryRecord:
    """Prompt/response text is kept only when `store_prompts`; the hash always is."""
    return TelemetryRecord(
        "llm_calls",
        {
            "trace_id": span.trace_id if span else None,
            "span_id": span.span_id if span else None,
            "module": facts.module,
            "node": span.name if span else None,
            "provider": facts.provider,
            "model": facts.model,
            "tier": facts.tier,
            "temperature": facts.temperature,
            "max_tokens": facts.max_tokens,
            "input_tokens": facts.input_tokens,
            "output_tokens": facts.output_tokens,
            "latency_ms": facts.latency_ms,
            "status": "error" if facts.error is not None else "ok",
            "error": facts.error,
            "prompt_hash": facts.prompt_hash,
            "prompt_text": facts.prompt_text if store_prompts else None,
            "response_text": facts.response_text if store_prompts else None,
            "created_at": created_at,
        },
    )
