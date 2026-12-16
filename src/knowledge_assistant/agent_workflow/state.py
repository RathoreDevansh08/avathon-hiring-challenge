"""`AgentState`: the Pydantic state persisted in every LangGraph checkpoint.

Fields written by the parallel category agents use merge reducers so concurrent writes in the
same super-step combine instead of conflicting.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from knowledge_assistant.agent_workflow.models import (
    CategoryConfig,
    Citation,
    Finding,
    HitlMode,
    NodeName,
    QuestionShape,
)
from knowledge_assistant.identity import AccessContext
from knowledge_assistant.retrieval import Category, SearchFilters
from knowledge_assistant.telemetry import ReviewAction

GuardrailVerdict = Literal["in_scope", "out_of_scope", "unsafe"]
RunProgress = Literal["running", "completed", "refused"]
# Structured graph tools a category agent may call for relational / mixed questions.
RelationalIntent = Literal["decisions", "action_items", "people", "related", "timeline"]


class ChunkRef(BaseModel):
    """A retrieved chunk the user is allowed to see (it came from an ACL-filtered query)."""

    chunk_id: str
    doc_id: str
    title: str
    category: Category
    text: str
    section_path: str = ""
    score: float = 0.0
    rerank_score: float | None = None


class Verification(BaseModel):
    faithfulness: float
    unsupported_claims: list[str] = Field(default_factory=list)


class StepRecord(BaseModel):
    """One executed node. Review nodes re-emit the reviewed record with a new review_action."""

    step_id: str
    node: NodeName
    category: Category | None = None
    started_at: datetime
    latency_ms: float
    summary: str
    output: dict[str, Any] = Field(default_factory=dict)
    hyperparams: dict[str, Any] = Field(default_factory=dict)
    review_action: ReviewAction = "auto"


def merge_by_category[T](left: dict[Category, T], right: dict[Category, T]) -> dict[Category, T]:
    return {**left, **right}


def merge_steps(left: list[StepRecord], right: list[StepRecord]) -> list[StepRecord]:
    """Append new records; a record whose step_id already exists replaces it in place."""
    merged = list(left)
    index = {step.step_id: i for i, step in enumerate(merged)}
    for step in right:
        if step.step_id in index:
            merged[index[step.step_id]] = step
        else:
            index[step.step_id] = len(merged)
            merged.append(step)
    return merged


class AgentState(BaseModel):
    thread_id: str
    trace_id: UUID | None = None
    user: AccessContext
    hitl_mode: HitlMode = "manual"
    query: str
    user_filters: SearchFilters = Field(default_factory=SearchFilters)
    candidate_doc_ids: list[str] = Field(default_factory=list)

    guardrail_verdict: GuardrailVerdict | None = None
    rewritten_query: str | None = None
    question_shape: QuestionShape | None = None
    relational_intents: list[RelationalIntent] = Field(default_factory=list)
    filters: SearchFilters = Field(default_factory=SearchFilters)
    categories: list[Category] = Field(default_factory=list)
    configs: dict[Category, CategoryConfig] = Field(default_factory=dict)

    findings: Annotated[dict[Category, list[Finding]], merge_by_category] = Field(
        default_factory=dict
    )
    evidence: Annotated[dict[Category, list[ChunkRef]], merge_by_category] = Field(
        default_factory=dict
    )
    candidate_chunks: list[ChunkRef] = Field(default_factory=list)
    merged_chunks: list[ChunkRef] = Field(default_factory=list)
    pinned_doc_ids: list[str] = Field(default_factory=list)
    excluded_doc_ids: list[str] = Field(default_factory=list)

    draft_answer: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    verification: Verification | None = None
    revision_count: int = 0
    review_instruction: str | None = None

    status: RunProgress = "running"
    refusal_reason: str | None = None
    steps: Annotated[list[StepRecord], merge_steps] = Field(default_factory=list)


@dataclass
class NodeResult:
    """What a node implementation returns; the graph wrapper turns it into a state update."""

    update: dict[str, Any]
    summary: str
    output: dict[str, Any] = field(default_factory=dict)
    hyperparams: dict[str, Any] = field(default_factory=dict)
    goto: str | None = None
