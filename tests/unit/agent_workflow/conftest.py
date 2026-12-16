"""Shared fixtures: an AccessContext, stubbed retrieval, scripted FakeLLM replies, AgentDeps."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any, Literal
from uuid import UUID, uuid4

import pytest
from pydantic import BaseModel

from knowledge_assistant.agent_workflow.answer import (
    ClaimCheck,
    SynthesisOutput,
    VerificationOutput,
)
from knowledge_assistant.agent_workflow.category_agents import ExtractedFinding, ExtractedFindings
from knowledge_assistant.agent_workflow.configs import ConfigProposals
from knowledge_assistant.agent_workflow.deps import AgentDeps
from knowledge_assistant.agent_workflow.guardrail import GuardrailDecision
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
from knowledge_assistant.telemetry import AgentStepEvent, TraceContext

TODAY = date(2026, 12, 15)
NOW = datetime(2026, 12, 15, 9, 0, tzinfo=UTC)

# FakeLLM picks the first key found in the last user message, so the most specific keys come
# first and the generic understand_query key ("Question:\n") last.
GUARDRAIL_KEY = "Question to classify"
CONFIG_KEY = "Question shape:"
VERIFY_KEY = "Answer to check"
EXTRACT_KEY = "Evidence:\n"
SYNTH_KEY = "Sources:\n"
UNDERSTAND_KEY = "Question:\n"


def make_ctx(username: str = "priya.nair", user_id: UUID | None = None) -> AccessContext:
    return AccessContext(
        user_id=user_id or uuid4(),
        username=username,
        person_id=f"person:{username}",
        display_name=username.replace(".", " ").title(),
        team_ids=frozenset({"team:grid-ops"}),
        access_item_ids=frozenset({"ai:grid-ops-channel", "ai:contracts"}),
    )


def chunk_hit(
    chunk_id: str,
    doc_id: str,
    text: str,
    *,
    category: Category = Category.ENTERPRISE,
    sub_type: SubType = SubType.CONTRACT,
    title: str = "Voltix master agreement",
    score: float = 0.5,
) -> ChunkHit:
    return ChunkHit(
        chunk_id=chunk_id,
        doc_id=doc_id,
        title=title,
        sub_type=sub_type,
        category=category,
        text=text,
        char_start=0,
        char_end=len(text),
        score=score,
    )


@dataclass
class FakeRetrieval:
    """Stubbed retrieval API. Only returns chunks of the requested categories / doc ids."""

    chunks: list[ChunkHit] = field(default_factory=list)
    mentions: dict[str, ResolvedRef] = field(default_factory=dict)
    graph_results: dict[str, GraphResult] = field(default_factory=dict)
    decisions: list[DecisionView] = field(default_factory=list)
    action_items: list[ActionItemView] = field(default_factory=list)
    requests: list[SearchRequest] = field(default_factory=list)
    graph_calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    tool_calls: list[str] = field(default_factory=list)

    def retrieve_chunks(self, req: SearchRequest, ctx: AccessContext) -> ChunkResults:
        self.requests.append(req)
        hits = [
            c
            for c in self.chunks
            if (not req.filters.categories or c.category in req.filters.categories)
            and (not req.filters.doc_ids or c.doc_id in req.filters.doc_ids)
        ]
        return ChunkResults(hits=hits[: req.k], latency_ms=1.0)

    def resolve_mentions(self, text: str, ctx: AccessContext) -> list[ResolvedRef]:
        ref = self.mentions.get(text)
        return [ref] if ref else []

    def graph_query(
        self, template: TemplateId, params: dict[str, Any], ctx: AccessContext
    ) -> GraphResult:
        self.graph_calls.append((template, params))
        return self.graph_results.get(template, GraphResult(template=template))

    def list_action_items(
        self,
        ctx: AccessContext,
        *,
        owner: str | None = None,
        status: Literal["open", "done"] | None = None,
        due_from: date | None = None,
        due_to: date | None = None,
        entities: list[str] | None = None,
    ) -> list[ActionItemView]:
        self.tool_calls.append("action_items")
        return self.action_items

    def list_decisions(
        self,
        ctx: AccessContext,
        *,
        entities: list[str] | None = None,
        date_from: date | None = None,
        date_to: date | None = None,
        containers: list[str] | None = None,
    ) -> list[DecisionView]:
        self.tool_calls.append("decisions")
        return self.decisions


@contextmanager
def fake_trace(
    name: str,
    *,
    user_id: str | None = None,
    session_id: str | None = None,
    attrs: Any = None,
) -> Iterator[TraceContext]:
    yield TraceContext(trace_id=uuid4(), span_id=uuid4(), name=name)


def default_replies(**overrides: BaseModel | str) -> dict[str, BaseModel | str]:
    """Scripted replies for a happy-path enterprise question; override any step by key."""
    replies: dict[str, BaseModel | str] = {
        GUARDRAIL_KEY: GuardrailDecision(verdict="in_scope"),
        CONFIG_KEY: ConfigProposals(),
        VERIFY_KEY: VerificationOutput(
            claims=[ClaimCheck(claim="The notice period is 90 days.", cited=[1], supported=True)]
        ),
        EXTRACT_KEY: ExtractedFindings(
            findings=[
                ExtractedFinding(
                    claim="The notice period is 90 days.", chunk_refs=["c1"], confidence=0.9
                )
            ]
        ),
        SYNTH_KEY: SynthesisOutput(answer="The notice period is 90 days [1].", sufficient=True),
        UNDERSTAND_KEY: QueryAnalysis(
            rewritten_query="Voltix contract notice period",
            question_shape="lookup",
            categories=[Category.ENTERPRISE],
        ),
    }
    replies.update(overrides)
    ordered = [GUARDRAIL_KEY, CONFIG_KEY, VERIFY_KEY, EXTRACT_KEY, SYNTH_KEY, UNDERSTAND_KEY]
    return {key: replies[key] for key in ordered} | {
        k: v for k, v in replies.items() if k not in ordered
    }


@pytest.fixture
def ctx() -> AccessContext:
    return make_ctx()


@pytest.fixture
def other_ctx() -> AccessContext:
    return make_ctx("rahul.mehta")


@pytest.fixture
def replies() -> Callable[..., dict[str, BaseModel | str]]:
    """`replies(**{KEY: reply})` → the full scripted reply table with overrides."""
    return default_replies


@pytest.fixture
def make_chunk() -> Callable[..., ChunkHit]:
    return chunk_hit


@pytest.fixture
def retrieval() -> FakeRetrieval:
    return FakeRetrieval(
        chunks=[
            chunk_hit("ch-1", "ENT-CON-003", "The Voltix contract notice period is 90 days."),
            chunk_hit("ch-2", "ENT-CON-003", "Voltix contract renewal is automatic yearly."),
            chunk_hit(
                "ch-3",
                "COL-EML-001",
                "Priya asked about the Voltix contract notice period.",
                category=Category.COLLABORATION,
                sub_type=SubType.EMAIL_THREAD,
                title="Re: Voltix notice",
            ),
        ]
    )


@pytest.fixture
def recorded_steps() -> list[AgentStepEvent]:
    return []


@pytest.fixture
def make_deps(
    retrieval: FakeRetrieval, recorded_steps: list[AgentStepEvent]
) -> Callable[..., AgentDeps]:
    def build(llm: FakeLLM | None = None, **replies: BaseModel | str) -> AgentDeps:
        return AgentDeps(
            llm=llm or FakeLLM(default_replies(**replies)),
            reranker=FakeReranker(),
            retrieve_chunks=retrieval.retrieve_chunks,
            resolve_mentions=retrieval.resolve_mentions,
            graph_query=retrieval.graph_query,
            list_action_items=retrieval.list_action_items,
            list_decisions=retrieval.list_decisions,
            record_step=recorded_steps.append,
            open_trace=fake_trace,
            today=lambda: TODAY,
            now=lambda: NOW,
        )

    return build
