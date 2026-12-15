"""Public API of the agent-workflow module (spec/SPEC-agent-workflow.md). CONTRACT: stubs.

The UI renders `RunStatus` / `RunView`; all functions check that `ctx.user_id` owns the thread.
"""

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from knowledge_assistant.identity import AccessContext
from knowledge_assistant.retrieval import Category, SearchFilters

HitlMode = Literal["manual", "auto"]
QuestionShape = Literal["lookup", "relational", "mixed"]
NodeName = Literal[
    "guardrail",
    "refuse",
    "understand_query",
    "select_configs",
    "collaboration_agent",
    "enterprise_agent",
    "knowledge_agent",
    "merge_rerank",
    "synthesize",
    "verify",
]
# HITL interrupt points (SPEC-agent-workflow): plan, sources, answer.
InterruptPoint = Literal["plan", "sources", "answer"]
RunState = Literal["running", "awaiting_review", "completed", "refused", "failed"]


class AgentRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    filters: SearchFilters = Field(default_factory=SearchFilters)
    candidate_doc_ids: list[str] = Field(default_factory=list)  # "summarize these results"
    session_id: UUID | None = None


class CategoryConfig(BaseModel):
    category: Category
    temperature: float
    k: int
    rerank_threshold: float
    graph_expand: bool
    answer_style: str
    clamped: list[str] = Field(default_factory=list)  # fields the config agent tried to exceed


class Citation(BaseModel):
    n: int
    doc_id: str
    chunk_id: str
    title: str
    quote: str


class Finding(BaseModel):
    category: Category
    claim: str
    chunk_ids: list[str] = Field(default_factory=list)
    graph_evidence: list[str] = Field(default_factory=list)
    confidence: float


class ReviewCommand(BaseModel):
    action: Literal["approve", "edit", "reject"]
    patch: dict[str, Any] = Field(default_factory=dict)  # validated against the state schema
    instruction: str | None = None  # for "reject" = regenerate with this instruction


class StepView(BaseModel):
    checkpoint_id: str
    node: NodeName
    started_at: datetime
    latency_ms: float
    summary: str
    output: dict[str, Any] = Field(default_factory=dict)  # intermediate result for the expander
    review_action: str = "auto"


class PendingReview(BaseModel):
    point: InterruptPoint
    payload: dict[str, Any]  # what the UI shows and lets the user edit at this point
    editable_fields: list[str]


class RunStatus(BaseModel):
    thread_id: str
    state: RunState
    hitl_mode: HitlMode
    pending: PendingReview | None = None
    trace_id: UUID | None = None


class RunView(RunStatus):
    query: str
    rewritten_query: str | None = None
    question_shape: QuestionShape | None = None
    filters: SearchFilters = Field(default_factory=SearchFilters)
    categories: list[Category] = Field(default_factory=list)
    configs: list[CategoryConfig] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    answer: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    faithfulness: float | None = None
    unsupported_claims: list[str] = Field(default_factory=list)
    refusal_reason: str | None = None
    steps: list[StepView] = Field(default_factory=list)


class ThreadNotFound(Exception):
    """Unknown thread, or not owned by the caller (deliberately indistinguishable)."""


def start_run(req: AgentRequest, ctx: AccessContext, *, hitl_mode: HitlMode) -> RunStatus:
    raise NotImplementedError("contract stub: implemented by the agent-workflow module")


def resume(thread_id: str, ctx: AccessContext, command: ReviewCommand) -> RunStatus:
    raise NotImplementedError("contract stub: implemented by the agent-workflow module")


def get_run(thread_id: str, ctx: AccessContext) -> RunView:
    raise NotImplementedError("contract stub: implemented by the agent-workflow module")


def list_steps(thread_id: str, ctx: AccessContext) -> list[StepView]:
    raise NotImplementedError("contract stub: implemented by the agent-workflow module")


def rewind(
    thread_id: str, checkpoint_id: str, ctx: AccessContext, *, patch: dict[str, Any]
) -> RunStatus:
    """Fork from an earlier checkpoint with an edited state and resume (stretch)."""
    raise NotImplementedError("contract stub: implemented by the agent-workflow module")
