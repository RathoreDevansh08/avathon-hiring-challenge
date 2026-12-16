"""Tracing, event recording and analytics views. See spec/SPEC-telemetry.md."""

from knowledge_assistant.telemetry.api import (
    AgentStepEvent,
    InstrumentedLLMClient,
    RetrievalEvent,
    ReviewAction,
    TelemetrySink,
    TraceContext,
    configure_logging,
    current_trace_id,
    flush,
    get_sink,
    instrument,
    record_agent_step,
    record_feedback,
    record_retrieval,
    trace,
    traced,
)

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
