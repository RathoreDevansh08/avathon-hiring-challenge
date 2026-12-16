"""Pydantic models crossing the telemetry boundary (re-exported by `api.py`)."""

from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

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
