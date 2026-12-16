"""T7.9: PostgresSaver in schema `agent` — a run survives a process restart between reviews."""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.engine import URL

from knowledge_assistant.agent_workflow.answer import (
    ClaimCheck,
    SynthesisOutput,
    VerificationOutput,
)
from knowledge_assistant.agent_workflow.category_agents import ExtractedFinding, ExtractedFindings
from knowledge_assistant.agent_workflow.checkpoint import create_checkpointer, create_pool
from knowledge_assistant.agent_workflow.configs import ConfigProposals
from knowledge_assistant.agent_workflow.deps import AgentDeps
from knowledge_assistant.agent_workflow.guardrail import GuardrailDecision
from knowledge_assistant.agent_workflow.models import AgentRequest, ReviewCommand
from knowledge_assistant.agent_workflow.service import AgentService
from knowledge_assistant.agent_workflow.understand import QueryAnalysis
from knowledge_assistant.identity import AccessContext
from knowledge_assistant.platform import FakeLLM, FakeReranker
from knowledge_assistant.retrieval import (
    ActionItemView,
    Category,
    ChunkHit,
    ChunkResults,
    DecisionView,
    GraphResult,
    ResolvedRef,
    SearchRequest,
    SubType,
    TemplateId,
)
from knowledge_assistant.telemetry import TraceContext

pytestmark = pytest.mark.integration

APPROVE = ReviewCommand(action="approve")
CHUNK = ChunkHit(
    chunk_id="ch-1",
    doc_id="ENT-CON-003",
    title="Voltix master agreement",
    sub_type=SubType.CONTRACT,
    category=Category.ENTERPRISE,
    text="The Voltix contract notice period is 90 days.",
    char_start=0,
    char_end=46,
    score=0.9,
)


def _retrieve(req: SearchRequest, ctx: AccessContext) -> ChunkResults:
    return ChunkResults(hits=[CHUNK], latency_ms=1.0)


def _resolve(text: str, ctx: AccessContext) -> list[ResolvedRef]:
    return []


def _graph(template: TemplateId, params: dict[str, Any], ctx: AccessContext) -> GraphResult:
    return GraphResult(template=template)


def _action_items(ctx: AccessContext, **_: Any) -> list[ActionItemView]:
    return []


def _decisions(ctx: AccessContext, **_: Any) -> list[DecisionView]:
    return []


@contextmanager
def _trace(name: str, **_: Any) -> Iterator[TraceContext]:
    yield TraceContext(trace_id=uuid4(), span_id=uuid4(), name=name)


def _deps() -> AgentDeps:
    llm = FakeLLM(
        {
            "Question to classify": GuardrailDecision(verdict="in_scope"),
            "Question shape:": ConfigProposals(),
            "Answer to check": VerificationOutput(
                claims=[ClaimCheck(claim="90 days", cited=[1], supported=True)]
            ),
            "Evidence:\n": ExtractedFindings(
                findings=[ExtractedFinding(claim="90 days", chunk_refs=["c1"], confidence=0.9)]
            ),
            "Sources:\n": SynthesisOutput(answer="The notice period is 90 days [1]."),
            "Question:\n": QueryAnalysis(
                rewritten_query="Voltix contract notice period", categories=[Category.ENTERPRISE]
            ),
        }
    )
    return AgentDeps(
        llm=llm,
        reranker=FakeReranker(),
        retrieve_chunks=_retrieve,
        resolve_mentions=_resolve,
        graph_query=_graph,
        list_action_items=_action_items,
        list_decisions=_decisions,
        record_step=lambda event: None,
        open_trace=_trace,
        today=lambda: date(2026, 12, 15),
    )


def _ctx() -> AccessContext:
    return AccessContext(
        user_id=uuid4(),
        username="priya.nair",
        person_id="person:priya.nair",
        display_name="Priya Nair",
        team_ids=frozenset({"team:grid-ops"}),
        access_item_ids=frozenset({"ai:contracts"}),
    )


def test_checkpoint_tables_live_in_the_agent_schema(
    migrated_engine: Engine, test_database_url: URL
) -> None:
    pool = create_pool(test_database_url.render_as_string(hide_password=False))
    try:
        create_checkpointer(pool)
    finally:
        pool.close()

    with migrated_engine.connect() as conn:
        tables = set(
            conn.execute(
                text(
                    "SELECT table_name FROM information_schema.tables WHERE table_schema = 'agent'"
                )
            ).scalars()
        )
    assert {"checkpoints", "checkpoint_blobs", "checkpoint_writes"} <= tables


def test_resume_continues_from_the_persisted_checkpoint_after_a_restart(
    migrated_engine: Engine, test_database_url: URL
) -> None:
    url = test_database_url.render_as_string(hide_password=False)
    ctx = _ctx()
    request = AgentRequest(query="What is the notice period in the Voltix contract?")

    first_pool = create_pool(url)
    try:
        first = AgentService(_deps(), create_checkpointer(first_pool))
        status = first.start_run(request, ctx, hitl_mode="manual")
        assert status.pending is not None
        assert status.pending.point == "plan"
        status = first.resume(status.thread_id, ctx, APPROVE)
        assert status.pending is not None
        assert status.pending.point == "sources"
    finally:
        first_pool.close()  # the "process" goes away between HITL#1 and HITL#2

    second_pool = create_pool(url)
    try:
        second = AgentService(_deps(), create_checkpointer(second_pool))
        status = second.resume(status.thread_id, ctx, APPROVE)
        assert status.pending is not None
        assert status.pending.point == "answer"
        status = second.resume(status.thread_id, ctx, APPROVE)
        assert status.state == "completed"

        run = second.get_run(status.thread_id, ctx)
        assert run.answer == "The notice period is 90 days [1]."
        assert [c.chunk_id for c in run.citations] == ["ch-1"]
        assert run.steps[0].node == "guardrail"
    finally:
        second_pool.close()
