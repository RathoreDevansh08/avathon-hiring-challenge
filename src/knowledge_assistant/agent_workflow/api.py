"""Public API of the agent-workflow module (spec/SPEC-agent-workflow.md).

The UI renders `RunStatus` / `RunView`; all functions check that `ctx.user_id` owns the thread.
The boundary models live in `models.py` and are re-exported here unchanged.
"""

from typing import Any

from knowledge_assistant.agent_workflow.models import (
    AgentRequest,
    CategoryConfig,
    Citation,
    Finding,
    HitlMode,
    InterruptPoint,
    InvalidReview,
    NodeName,
    PendingReview,
    QuestionShape,
    ReviewCommand,
    RunState,
    RunStatus,
    RunView,
    StepView,
    ThreadNotFound,
)
from knowledge_assistant.identity import AccessContext

__all__ = [
    "AgentRequest",
    "CategoryConfig",
    "Citation",
    "Finding",
    "HitlMode",
    "InterruptPoint",
    "InvalidReview",
    "NodeName",
    "PendingReview",
    "QuestionShape",
    "ReviewCommand",
    "RunState",
    "RunStatus",
    "RunView",
    "StepView",
    "ThreadNotFound",
    "get_run",
    "list_steps",
    "resume",
    "rewind",
    "start_run",
]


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
