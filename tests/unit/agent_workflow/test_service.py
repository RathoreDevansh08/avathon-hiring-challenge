"""T7.7: HITL interrupts, auto mode, start_run / resume / get_run / list_steps, ownership."""

from collections.abc import Callable
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from knowledge_assistant.agent_workflow.deps import AgentDeps
from knowledge_assistant.agent_workflow.guardrail import GuardrailDecision
from knowledge_assistant.agent_workflow.models import (
    AgentRequest,
    InvalidReview,
    ReviewCommand,
    ThreadNotFound,
)
from knowledge_assistant.agent_workflow.review import EDITABLE_FIELDS
from knowledge_assistant.agent_workflow.service import AgentService
from knowledge_assistant.identity import AccessContext
from knowledge_assistant.platform import FakeLLM
from knowledge_assistant.retrieval import Category, SearchFilters
from knowledge_assistant.telemetry import AgentStepEvent

REQUEST = AgentRequest(query="What is the notice period in the Voltix contract?")
APPROVE = ReviewCommand(action="approve")


@pytest.fixture
def service(make_deps: Callable[..., AgentDeps]) -> AgentService:
    return AgentService(make_deps(), InMemorySaver())


def test_manual_run_stops_at_each_review_point_and_ends_with_a_cited_answer(
    service: AgentService, ctx: AccessContext
) -> None:
    status = service.start_run(REQUEST, ctx, hitl_mode="manual")

    assert status.state == "awaiting_review"
    assert status.pending is not None
    assert status.pending.point == "plan"
    assert status.pending.editable_fields == EDITABLE_FIELDS["plan"]
    assert status.pending.payload["categories"] == ["enterprise"]
    assert status.trace_id is not None

    status = service.resume(status.thread_id, ctx, APPROVE)
    assert status.pending is not None
    assert status.pending.point == "sources"
    assert status.pending.payload["candidates"]

    status = service.resume(status.thread_id, ctx, APPROVE)
    assert status.pending is not None
    assert status.pending.point == "answer"

    status = service.resume(status.thread_id, ctx, APPROVE)
    assert status.state == "completed"
    assert status.pending is None

    run = service.get_run(status.thread_id, ctx)
    assert run.answer == "The notice period is 90 days [1]."
    assert [c.chunk_id for c in run.citations] == ["ch-1"]
    assert run.faithfulness == 1.0
    assert run.configs[0].category == Category.ENTERPRISE
    assert run.configs[0].temperature == 0.0
    reviewed = {s.node: s.review_action for s in run.steps}
    assert reviewed["understand_query"] == "approved"
    assert reviewed["merge_rerank"] == "approved"
    assert reviewed["verify"] == "approved"


def test_auto_mode_runs_straight_through(
    service: AgentService, ctx: AccessContext, recorded_steps: list[AgentStepEvent]
) -> None:
    status = service.start_run(REQUEST, ctx, hitl_mode="auto")

    assert status.state == "completed"
    steps = service.list_steps(status.thread_id, ctx)
    assert [s.node for s in steps] == [
        "guardrail",
        "understand_query",
        "select_configs",
        "enterprise_agent",
        "merge_rerank",
        "synthesize",
        "verify",
    ]
    assert all(s.review_action == "auto" for s in steps)
    assert all(s.checkpoint_id for s in steps)
    assert [e.node for e in recorded_steps] == [s.node for s in steps]


def test_out_of_scope_question_is_refused(
    make_deps: Callable[..., AgentDeps], ctx: AccessContext, replies: Callable[..., Any]
) -> None:
    llm = FakeLLM(
        replies(
            **{"Question to classify": GuardrailDecision(verdict="out_of_scope", reason="Nope.")}
        )
    )
    service = AgentService(make_deps(llm=llm), InMemorySaver())

    status = service.start_run(AgentRequest(query="Best pizza in town?"), ctx, hitl_mode="manual")

    assert status.state == "refused"
    run = service.get_run(status.thread_id, ctx)
    assert run.refusal_reason == "Nope."
    assert run.answer is None


def test_plan_edit_is_applied_and_user_fields_are_immutable(
    service: AgentService, ctx: AccessContext, retrieval: Any
) -> None:
    status = service.start_run(REQUEST, ctx, hitl_mode="manual")

    with pytest.raises(InvalidReview):
        service.resume(
            status.thread_id, ctx, ReviewCommand(action="edit", patch={"user": {"user_id": "x"}})
        )
    with pytest.raises(InvalidReview):
        service.resume(
            status.thread_id, ctx, ReviewCommand(action="edit", patch={"categories": []})
        )

    status = service.resume(
        status.thread_id,
        ctx,
        ReviewCommand(
            action="edit",
            patch={
                "categories": ["collaboration"],
                "filters": SearchFilters(entities=["org:voltix"]).model_dump(mode="json"),
            },
        ),
    )

    assert status.pending is not None
    assert status.pending.point == "sources"
    assert retrieval.requests[-1].filters.categories == [Category.COLLABORATION]
    assert retrieval.requests[-1].filters.entities == ["org:voltix"]
    run = service.get_run(status.thread_id, ctx)
    assert run.categories == [Category.COLLABORATION]
    assert next(s for s in run.steps if s.node == "understand_query").review_action == "edited"


def test_rejecting_the_plan_reruns_understand_query_with_the_instruction(
    make_deps: Callable[..., AgentDeps], ctx: AccessContext, replies: Callable[..., Any]
) -> None:
    llm = FakeLLM(replies())
    service = AgentService(make_deps(llm=llm), InMemorySaver())
    status = service.start_run(REQUEST, ctx, hitl_mode="manual")

    status = service.resume(
        status.thread_id, ctx, ReviewCommand(action="reject", instruction="only contracts")
    )

    assert status.pending is not None
    assert status.pending.point == "plan"
    assert "only contracts" in llm.calls[-1].messages[-1].content


def test_source_exclusion_removes_documents_from_the_answer_context(
    service: AgentService, ctx: AccessContext
) -> None:
    status = service.start_run(REQUEST, ctx, hitl_mode="manual")
    status = service.resume(status.thread_id, ctx, APPROVE)

    status = service.resume(
        status.thread_id,
        ctx,
        ReviewCommand(action="edit", patch={"excluded_doc_ids": ["ENT-CON-003"]}),
    )

    assert status.pending is not None
    assert status.pending.point == "answer"
    assert status.pending.payload["answer"] == "Not found in accessible documents."


def test_answer_edit_completes_with_recomputed_citations(
    service: AgentService, ctx: AccessContext
) -> None:
    status = service.start_run(REQUEST, ctx, hitl_mode="manual")
    for _ in range(2):
        status = service.resume(status.thread_id, ctx, APPROVE)

    status = service.resume(
        status.thread_id,
        ctx,
        ReviewCommand(action="edit", patch={"draft_answer": "Ninety days [1]."}),
    )

    assert status.state == "completed"
    run = service.get_run(status.thread_id, ctx)
    assert run.answer == "Ninety days [1]."
    assert [c.n for c in run.citations] == [1]


def test_other_users_cannot_see_or_resume_a_thread(
    service: AgentService, ctx: AccessContext, other_ctx: AccessContext
) -> None:
    status = service.start_run(REQUEST, ctx, hitl_mode="manual")

    with pytest.raises(ThreadNotFound):
        service.get_run(status.thread_id, other_ctx)
    with pytest.raises(ThreadNotFound):
        service.resume(status.thread_id, other_ctx, APPROVE)
    with pytest.raises(ThreadNotFound):
        service.list_steps("no-such-thread", ctx)


def test_resume_without_pending_review_is_rejected(
    service: AgentService, ctx: AccessContext
) -> None:
    status = service.start_run(REQUEST, ctx, hitl_mode="auto")

    with pytest.raises(InvalidReview):
        service.resume(status.thread_id, ctx, APPROVE)


def test_llm_failure_marks_the_run_failed(
    make_deps: Callable[..., AgentDeps], ctx: AccessContext, replies: Callable[..., Any]
) -> None:
    llm = FakeLLM(replies(**{"Question:\n": "not json"}))
    service = AgentService(make_deps(llm=llm), InMemorySaver())

    status = service.start_run(REQUEST, ctx, hitl_mode="auto")

    assert status.state == "failed"
