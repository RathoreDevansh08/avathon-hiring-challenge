"""Pure builders that turn events into `TelemetryRecord`s. No I/O."""

import json
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from knowledge_assistant.telemetry.context import FinishedSpan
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
