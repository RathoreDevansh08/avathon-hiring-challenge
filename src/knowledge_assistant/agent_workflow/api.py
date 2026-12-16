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
from knowledge_assistant.agent_workflow.service import default_service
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
    """Run until the first review point (manual) or to the end (auto)."""
    return default_service().start_run(req, ctx, hitl_mode=hitl_mode)


def resume(thread_id: str, ctx: AccessContext, command: ReviewCommand) -> RunStatus:
    """Answer the pending review. Raises InvalidReview for a bad patch or no pending review."""
    return default_service().resume(thread_id, ctx, command)


def get_run(thread_id: str, ctx: AccessContext) -> RunView:
    return default_service().get_run(thread_id, ctx)


def list_steps(thread_id: str, ctx: AccessContext) -> list[StepView]:
    return default_service().list_steps(thread_id, ctx)


def rewind(
    thread_id: str, checkpoint_id: str, ctx: AccessContext, *, patch: dict[str, Any]
) -> RunStatus:
    """Fork from an earlier checkpoint with an edited state and resume (stretch).

    `checkpoint_id` is a `StepView.checkpoint_id` from `list_steps`; `patch` may set plan and
    source fields only. The original branch's checkpoints are kept.
    """
    return default_service().rewind(thread_id, checkpoint_id, ctx, patch=patch)
