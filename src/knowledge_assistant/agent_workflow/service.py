"""`AgentService`: start / resume / inspect / rewind runs of the compiled agent graph.

One instance per process (see `default_service`). Every public method checks that the caller
owns the thread and raises `ThreadNotFound` otherwise, so unknown and foreign threads look the
same.
"""

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from typing import Any
from uuid import UUID, uuid4

import structlog
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command, StateSnapshot

from knowledge_assistant.agent_workflow.answer import MergeRerankNode, SynthesizeNode, VerifyNode
from knowledge_assistant.agent_workflow.category_agents import CategoryAgent
from knowledge_assistant.agent_workflow.checkpoint import get_checkpointer
from knowledge_assistant.agent_workflow.configs import SelectConfigsNode
from knowledge_assistant.agent_workflow.deps import AgentDeps, default_deps
from knowledge_assistant.agent_workflow.graph import (
    AgentGraph,
    NodeImpls,
    build_graph,
    run_config,
)
from knowledge_assistant.agent_workflow.guardrail import GuardrailNode, refuse
from knowledge_assistant.agent_workflow.models import (
    AgentRequest,
    HitlMode,
    InvalidReview,
    PendingReview,
    ReviewCommand,
    RunState,
    RunStatus,
    RunView,
    StepView,
    ThreadNotFound,
)
from knowledge_assistant.agent_workflow.review import ReviewNode, validate_review
from knowledge_assistant.agent_workflow.rewind import fork_update
from knowledge_assistant.agent_workflow.state import AgentState, StepRecord
from knowledge_assistant.agent_workflow.understand import UnderstandQueryNode
from knowledge_assistant.identity import AccessContext
from knowledge_assistant.telemetry import AgentStepEvent

log = structlog.get_logger(__name__)


def default_impls(deps: AgentDeps) -> NodeImpls:
    return NodeImpls(
        guardrail=GuardrailNode(deps),
        refuse=refuse,
        understand_query=UnderstandQueryNode(deps),
        select_configs=SelectConfigsNode(deps),
        category_agent=lambda category: CategoryAgent(deps, category),
        merge_rerank=MergeRerankNode(deps),
        synthesize=SynthesizeNode(deps),
        verify=VerifyNode(deps),
        review_plan=ReviewNode(deps, "plan"),
        review_sources=ReviewNode(deps, "sources"),
        review_answer=ReviewNode(deps, "answer"),
    )


def checkpoint_id_of(snapshot: StateSnapshot) -> str:
    return str(snapshot.config["configurable"]["checkpoint_id"])


def branch_history(graph: AgentGraph, thread_id: str) -> list[StateSnapshot]:
    """Checkpoints of the current branch, oldest first (forks from rewinds are skipped)."""
    snapshots = list(graph.get_state_history(run_config(thread_id)))
    if not snapshots:
        return []
    by_id = {checkpoint_id_of(s): s for s in snapshots}
    branch: list[StateSnapshot] = []
    current: StateSnapshot | None = snapshots[0]  # newest first
    while current is not None:
        branch.append(current)
        parent = current.parent_config
        parent_id = parent["configurable"].get("checkpoint_id") if parent else None
        current = by_id.get(str(parent_id)) if parent_id else None
    return list(reversed(branch))


def first_seen_checkpoints(history: list[StateSnapshot]) -> dict[str, str]:
    """step_id → id of the first checkpoint (oldest first) whose state contains that step."""
    seen: dict[str, str] = {}
    for snapshot in history:
        # The pre-`__start__` checkpoint holds only defaults, not a full AgentState.
        for raw in snapshot.values.get("steps", []):
            step = StepRecord.model_validate(raw)
            seen.setdefault(step.step_id, checkpoint_id_of(snapshot))
    return seen


def to_step_view(step: StepRecord, checkpoint_id: str) -> StepView:
    return StepView(
        checkpoint_id=checkpoint_id,
        node=step.node,
        started_at=step.started_at,
        latency_ms=step.latency_ms,
        summary=step.summary,
        output=step.output,
        review_action=step.review_action,
    )


class AgentService:
    def __init__(
        self,
        deps: AgentDeps,
        checkpointer: BaseCheckpointSaver[Any],
        *,
        impls: NodeImpls | None = None,
    ) -> None:
        self._deps = deps
        self._graph = build_graph(deps, impls or default_impls(deps), checkpointer)
        self._running: set[str] = set()
        self._lock = threading.Lock()

    @property
    def graph(self) -> AgentGraph:
        return self._graph

    # --- public operations ------------------------------------------------------------------

    def start_run(self, req: AgentRequest, ctx: AccessContext, *, hitl_mode: HitlMode) -> RunStatus:
        thread_id = str(uuid4())
        user_filters = req.filters
        if req.session_id is not None and user_filters.session_id is None:
            user_filters = user_filters.model_copy(update={"session_id": req.session_id})
        with self._trace("agent.start_run", ctx, req.session_id) as trace_id:
            initial = AgentState(
                thread_id=thread_id,
                trace_id=trace_id,
                user=ctx,
                hitl_mode=hitl_mode,
                query=req.query,
                user_filters=user_filters,
                filters=user_filters,
                candidate_doc_ids=list(req.candidate_doc_ids),
            )
            self._invoke(initial, thread_id)
        return self._status(thread_id, ctx)

    def resume(self, thread_id: str, ctx: AccessContext, command: ReviewCommand) -> RunStatus:
        snapshot, state = self._load(thread_id, ctx)
        if not snapshot.interrupts:
            raise InvalidReview("No review is pending for this run")
        pending = PendingReview.model_validate(snapshot.interrupts[0].value)
        validate_review(pending.point, command)
        with self._trace("agent.resume", ctx, state.user_filters.session_id):
            self._invoke(Command(resume=command.model_dump(mode="json")), thread_id)
        return self._status(thread_id, ctx)

    def get_run(self, thread_id: str, ctx: AccessContext) -> RunView:
        snapshot, state = self._load(thread_id, ctx)
        status = self._status_from(snapshot, state)
        verification = state.verification
        return RunView(
            **status.model_dump(),
            query=state.query,
            rewritten_query=state.rewritten_query,
            question_shape=state.question_shape,
            filters=state.filters,
            categories=state.categories,
            configs=[state.configs[c] for c in state.categories if c in state.configs],
            findings=[f for c in state.categories for f in state.findings.get(c, [])],
            answer=state.draft_answer if status.state != "refused" else None,
            citations=state.citations,
            faithfulness=verification.faithfulness if verification else None,
            unsupported_claims=verification.unsupported_claims if verification else [],
            refusal_reason=state.refusal_reason if status.state == "refused" else None,
            steps=self._steps(thread_id, state),
        )

    def list_steps(self, thread_id: str, ctx: AccessContext) -> list[StepView]:
        _, state = self._load(thread_id, ctx)
        return self._steps(thread_id, state)

    def rewind(
        self, thread_id: str, checkpoint_id: str, ctx: AccessContext, *, patch: dict[str, Any]
    ) -> RunStatus:
        """Fork from an earlier step checkpoint with a patched state and resume the fork."""
        _, state = self._load(thread_id, ctx)
        snapshots = {
            checkpoint_id_of(s): s for s in self._graph.get_state_history(run_config(thread_id))
        }
        target = snapshots.get(checkpoint_id)
        if target is None:
            raise InvalidReview("Unknown checkpoint for this run")
        parent_id = (
            target.parent_config["configurable"].get("checkpoint_id")
            if target.parent_config
            else None
        )
        parent = snapshots.get(str(parent_id)) if parent_id else None
        values, as_node = fork_update(target, parent, patch)
        with self._trace("agent.rewind", ctx, state.user_filters.session_id):
            fork_config = self._graph.update_state(target.config, values, as_node=as_node)
            self._deps.record_step(
                AgentStepEvent(
                    thread_id=thread_id,
                    node=as_node,
                    output_summary={"patched_fields": sorted(patch)},
                    review_action="rewound",
                )
            )
            self._invoke(None, thread_id, config=fork_config)
        return self._status(thread_id, ctx)

    # --- internals --------------------------------------------------------------------------

    @contextmanager
    def _trace(
        self, name: str, ctx: AccessContext, session_id: UUID | None
    ) -> Iterator[UUID | None]:
        with self._deps.open_trace(
            name,
            user_id=str(ctx.user_id),
            session_id=str(session_id) if session_id else None,
        ) as trace:
            yield trace.trace_id

    def _invoke(
        self,
        payload: AgentState | Command[Any] | None,
        thread_id: str,
        *,
        config: RunnableConfig | None = None,
    ) -> None:
        with self._lock:
            self._running.add(thread_id)
        try:
            self._graph.invoke(payload, config or run_config(thread_id))
        except Exception:
            # The run is marked failed (its checkpoint stays resumable); never silently dropped.
            log.exception("agent_run_failed", thread_id=thread_id)
        finally:
            with self._lock:
                self._running.discard(thread_id)

    def _load(self, thread_id: str, ctx: AccessContext) -> tuple[StateSnapshot, AgentState]:
        snapshot = self._graph.get_state(run_config(thread_id))
        if not snapshot.values:
            raise ThreadNotFound(thread_id)
        state = AgentState.model_validate(snapshot.values)
        if state.user.user_id != ctx.user_id:
            raise ThreadNotFound(thread_id)
        return snapshot, state

    def _status(self, thread_id: str, ctx: AccessContext) -> RunStatus:
        snapshot, state = self._load(thread_id, ctx)
        return self._status_from(snapshot, state)

    def _status_from(self, snapshot: StateSnapshot, state: AgentState) -> RunStatus:
        pending = None
        run_state: RunState
        if snapshot.interrupts:
            pending = PendingReview.model_validate(snapshot.interrupts[0].value)
            run_state = "awaiting_review"
        elif state.status == "refused":
            run_state = "refused"
        elif state.status == "completed" and not snapshot.next:
            run_state = "completed"
        elif state.thread_id in self._running:
            run_state = "running"
        else:
            run_state = "failed"
        return RunStatus(
            thread_id=state.thread_id,
            state=run_state,
            hitl_mode=state.hitl_mode,
            pending=pending,
            trace_id=state.trace_id,
        )

    def _steps(self, thread_id: str, state: AgentState) -> list[StepView]:
        first_seen = first_seen_checkpoints(branch_history(self._graph, thread_id))
        latest = self._graph.get_state(run_config(thread_id))
        fallback = checkpoint_id_of(latest)
        return [to_step_view(s, first_seen.get(s.step_id, fallback)) for s in state.steps]


@lru_cache(maxsize=1)
def default_service() -> AgentService:
    """Process-wide service: real collaborators and the Postgres checkpointer."""
    return AgentService(default_deps(), get_checkpointer())
