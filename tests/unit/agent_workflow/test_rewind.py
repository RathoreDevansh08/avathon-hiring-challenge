"""T7.8 (stretch): rewind to an earlier step, change it, resume on a new branch."""

from collections.abc import Callable
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from knowledge_assistant.agent_workflow.deps import AgentDeps
from knowledge_assistant.agent_workflow.models import AgentRequest, InvalidReview, ThreadNotFound
from knowledge_assistant.agent_workflow.rewind import validate_rewind_patch
from knowledge_assistant.agent_workflow.service import AgentService
from knowledge_assistant.identity import AccessContext
from knowledge_assistant.retrieval import Category

REQUEST = AgentRequest(query="What is the notice period in the Voltix contract?")


@pytest.fixture
def service(make_deps: Callable[..., AgentDeps]) -> AgentService:
    return AgentService(make_deps(), InMemorySaver())


def test_rewind_to_the_plan_with_new_categories_forks_a_new_answer(
    service: AgentService, ctx: AccessContext, retrieval: Any
) -> None:
    first = service.start_run(REQUEST, ctx, hitl_mode="auto")
    steps = service.list_steps(first.thread_id, ctx)
    plan_checkpoint = next(s.checkpoint_id for s in steps if s.node == "understand_query")

    status = service.rewind(
        first.thread_id, plan_checkpoint, ctx, patch={"categories": ["collaboration"]}
    )

    assert status.state == "completed"
    run = service.get_run(first.thread_id, ctx)
    assert run.categories == [Category.COLLABORATION]
    assert [c.chunk_id for c in run.citations] == ["ch-3"]
    nodes = [s.node for s in run.steps]
    assert "collaboration_agent" in nodes
    assert "enterprise_agent" not in nodes  # the old branch's steps aren't in the new branch
    assert next(s for s in run.steps if s.node == "understand_query").review_action == "rewound"
    # the original branch is kept: its checkpoint is still in the thread history
    history_ids = {
        str(s.config["configurable"]["checkpoint_id"])
        for s in service.graph.get_state_history({"configurable": {"thread_id": first.thread_id}})
    }
    assert {s.checkpoint_id for s in steps} <= history_ids


def test_rewind_in_manual_mode_pauses_at_the_plan_again(
    service: AgentService, ctx: AccessContext
) -> None:
    status = service.start_run(REQUEST, ctx, hitl_mode="manual")
    plan_checkpoint = service.list_steps(status.thread_id, ctx)[-1].checkpoint_id

    status = service.rewind(
        status.thread_id, plan_checkpoint, ctx, patch={"rewritten_query": "Voltix renewal"}
    )

    assert status.pending is not None
    assert status.pending.point == "plan"
    assert status.pending.payload["rewritten_query"] == "Voltix renewal"


def test_rewind_rejects_user_fields_unknown_checkpoints_and_other_users(
    service: AgentService, ctx: AccessContext, other_ctx: AccessContext
) -> None:
    status = service.start_run(REQUEST, ctx, hitl_mode="auto")
    checkpoint = service.list_steps(status.thread_id, ctx)[1].checkpoint_id

    with pytest.raises(InvalidReview):
        service.rewind(status.thread_id, checkpoint, ctx, patch={"user": {}})
    with pytest.raises(InvalidReview):
        service.rewind(status.thread_id, "missing", ctx, patch={})
    with pytest.raises(ThreadNotFound):
        service.rewind(status.thread_id, checkpoint, other_ctx, patch={})


def test_rewind_patch_accepts_plan_and_source_fields_only() -> None:
    assert validate_rewind_patch({"pinned_doc_ids": ["D1"]}) == {"pinned_doc_ids": ["D1"]}
    with pytest.raises(InvalidReview):
        validate_rewind_patch({"draft_answer": "x"})
