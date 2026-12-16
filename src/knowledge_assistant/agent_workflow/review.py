"""HITL review points: plan (after understand_query), sources (after merge_rerank) and answer
(after verify).

In `manual` mode each review node calls `interrupt()` with a `PendingReview` payload and resumes
with a `ReviewCommand`. In `auto` mode it passes straight through. Patches are validated against
per-point schemas: only the listed fields are editable, so `user` / ACL fields never change.
"""

from dataclasses import dataclass
from typing import Any

from langgraph.graph import END
from langgraph.types import Command, interrupt
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from knowledge_assistant.agent_workflow.answer import build_citations, select_chunks
from knowledge_assistant.agent_workflow.deps import AgentDeps
from knowledge_assistant.agent_workflow.models import (
    InterruptPoint,
    InvalidReview,
    NodeName,
    PendingReview,
    QuestionShape,
    ReviewCommand,
)
from knowledge_assistant.agent_workflow.state import AgentState, StepRecord
from knowledge_assistant.retrieval import Category, SearchFilters
from knowledge_assistant.telemetry import AgentStepEvent, ReviewAction

PREVIEW_CHARS = 300


class PlanPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rewritten_query: str | None = Field(default=None, min_length=1, max_length=500)
    question_shape: QuestionShape | None = None
    categories: list[Category] | None = Field(default=None, min_length=1, max_length=3)
    filters: SearchFilters | None = None


class SourcesPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pinned_doc_ids: list[str] | None = None
    excluded_doc_ids: list[str] | None = None


class AnswerPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    draft_answer: str | None = Field(default=None, min_length=1, max_length=6000)


PATCH_MODELS: dict[InterruptPoint, type[BaseModel]] = {
    "plan": PlanPatch,
    "sources": SourcesPatch,
    "answer": AnswerPatch,
}
EDITABLE_FIELDS: dict[InterruptPoint, list[str]] = {
    point: list(model.model_fields) for point, model in PATCH_MODELS.items()
}
REVIEWED_NODE: dict[InterruptPoint, NodeName] = {
    "plan": "understand_query",
    "sources": "merge_rerank",
    "answer": "verify",
}
REVIEW_ACTIONS: dict[str, ReviewAction] = {
    "approve": "approved",
    "edit": "edited",
    "reject": "rejected",
}


def validate_patch(
    patch: dict[str, Any], model: type[BaseModel], editable: list[str]
) -> dict[str, Any]:
    """Validate a user patch; returns typed values for the fields it sets.

    Raises InvalidReview for unknown / non-editable fields (e.g. `user`) or invalid values.
    """
    forbidden = sorted(set(patch) - set(editable))
    if forbidden:
        raise InvalidReview(f"These fields can't be edited here: {', '.join(forbidden)}")
    try:
        validated = model.model_validate(patch)
    except ValidationError as error:
        raise InvalidReview(f"Invalid edit: {error.error_count()} problem(s)") from error
    values = {name: getattr(validated, name) for name in validated.model_fields_set}
    empty = sorted(name for name, value in values.items() if value is None)
    if empty:
        raise InvalidReview(f"These fields can't be empty: {', '.join(empty)}")
    return values


def validate_review(point: InterruptPoint, command: ReviewCommand) -> dict[str, Any]:
    if command.action != "edit":
        if command.patch:
            raise InvalidReview("Only an edit can carry a patch")
        return {}
    return validate_patch(command.patch, PATCH_MODELS[point], EDITABLE_FIELDS[point])


def review_payload(point: InterruptPoint, state: AgentState) -> dict[str, Any]:
    """What the UI shows at each review point (JSON-safe)."""
    if point == "plan":
        return {
            "query": state.query,
            "rewritten_query": state.rewritten_query,
            "question_shape": state.question_shape,
            "categories": [str(c) for c in state.categories],
            "filters": state.filters.model_dump(mode="json", by_alias=True, exclude_defaults=True),
        }
    if point == "sources":
        selected = {c.chunk_id for c in state.merged_chunks}
        return {
            "candidates": [
                {
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "title": c.title,
                    "category": str(c.category),
                    "rerank_score": c.rerank_score,
                    "preview": c.text[:PREVIEW_CHARS],
                    "selected": c.chunk_id in selected,
                }
                for c in state.candidate_chunks
            ],
            "findings": [
                f.model_dump(mode="json")
                for c in state.categories
                for f in state.findings.get(c, [])
            ],
            "pinned_doc_ids": state.pinned_doc_ids,
            "excluded_doc_ids": state.excluded_doc_ids,
        }
    verification = state.verification
    return {
        "answer": state.draft_answer,
        "citations": [c.model_dump(mode="json") for c in state.citations],
        "faithfulness": verification.faithfulness if verification else None,
        "unsupported_claims": verification.unsupported_claims if verification else [],
    }


def apply_patch(point: InterruptPoint, state: AgentState, values: dict[str, Any]) -> dict[str, Any]:
    """State update for an edit, including derived fields (merged chunks, citations)."""
    update = dict(values)
    if point == "sources":
        update["merged_chunks"] = select_chunks(
            state.candidate_chunks,
            state.configs,
            pinned_doc_ids=values.get("pinned_doc_ids", state.pinned_doc_ids),
            excluded_doc_ids=values.get("excluded_doc_ids", state.excluded_doc_ids),
        )
    if point == "answer" and "draft_answer" in values:
        update["citations"] = build_citations(values["draft_answer"], state.merged_chunks)
    return update


def reviewed_step(state: AgentState, node: NodeName) -> StepRecord | None:
    return next((s for s in reversed(state.steps) if s.node == node), None)


@dataclass(frozen=True)
class ReviewNode:
    deps: AgentDeps
    point: InterruptPoint

    def __call__(self, state: AgentState) -> Command[str]:
        if state.hitl_mode == "auto":
            return self._approve(state, {})
        pending = PendingReview(
            point=self.point,
            payload=review_payload(self.point, state),
            editable_fields=EDITABLE_FIELDS[self.point],
        )
        command = ReviewCommand.model_validate(interrupt(pending.model_dump(mode="json")))
        values = validate_review(self.point, command)
        self._record(state, command, values)
        update = self._mark_step(state, REVIEW_ACTIONS[command.action])
        if command.action == "reject":
            return self._reject(state, update, command.instruction)
        update.update(apply_patch(self.point, state, values))
        return self._approve(state, update)

    def _approve(self, state: AgentState, update: dict[str, Any]) -> Command[str]:
        if self.point == "plan":
            return Command(update=update, goto="select_configs")
        if self.point == "sources":
            return Command(update=update, goto="synthesize")
        return Command(update={**update, "status": "completed"}, goto=END)

    def _reject(
        self, state: AgentState, update: dict[str, Any], instruction: str | None
    ) -> Command[str]:
        update["review_instruction"] = instruction
        if self.point == "plan":
            return Command(update=update, goto="understand_query")
        if self.point == "sources":
            return Command(update=update, goto="select_configs")
        update.update({"revision_count": 0, "verification": None})
        return Command(update=update, goto="synthesize")

    def _mark_step(self, state: AgentState, action: ReviewAction) -> dict[str, Any]:
        step = reviewed_step(state, REVIEWED_NODE[self.point])
        if step is None:
            return {}
        return {"steps": [step.model_copy(update={"review_action": action})]}

    def _record(self, state: AgentState, command: ReviewCommand, values: dict[str, Any]) -> None:
        self.deps.record_step(
            AgentStepEvent(
                thread_id=state.thread_id,
                node=REVIEWED_NODE[self.point],
                input_summary={"review_point": self.point},
                output_summary={
                    "patched_fields": sorted(values),
                    "has_instruction": bool(command.instruction),
                },
                review_action=REVIEW_ACTIONS[command.action],
            )
        )
