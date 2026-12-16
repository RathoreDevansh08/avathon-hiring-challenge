"""Rewind (stretch): fork a run from an earlier step checkpoint with an edited state.

The fork is an `update_state` on the chosen checkpoint, applied as the node that produced it, so
LangGraph continues from that node's outgoing edges. The original checkpoints are kept.
"""

from typing import Any

from langgraph.types import StateSnapshot

from knowledge_assistant.agent_workflow.answer import select_chunks
from knowledge_assistant.agent_workflow.models import InvalidReview, NodeName
from knowledge_assistant.agent_workflow.review import PlanPatch, SourcesPatch, validate_patch
from knowledge_assistant.agent_workflow.state import AgentState

# Nodes whose successors are chosen at runtime (Command / END), so a fork can't continue there.
NOT_FORKABLE: frozenset[NodeName] = frozenset({"refuse", "verify"})
REWIND_EDITABLE = [*PlanPatch.model_fields, *SourcesPatch.model_fields]


def validate_rewind_patch(patch: dict[str, Any]) -> dict[str, Any]:
    """Plan and source fields only; `user`, ACL and run-control fields are never editable."""
    forbidden = sorted(set(patch) - set(REWIND_EDITABLE))
    if forbidden:
        raise InvalidReview(f"These fields can't be edited: {', '.join(forbidden)}")
    plan = {k: v for k, v in patch.items() if k in PlanPatch.model_fields}
    sources = {k: v for k, v in patch.items() if k in SourcesPatch.model_fields}
    return {
        **validate_patch(plan, PlanPatch, list(PlanPatch.model_fields)),
        **validate_patch(sources, SourcesPatch, list(SourcesPatch.model_fields)),
    }


def fork_update(
    target: StateSnapshot, parent: StateSnapshot | None, patch: dict[str, Any]
) -> tuple[dict[str, Any], NodeName]:
    """The state update and `as_node` that fork the run at `target`."""
    state = AgentState.model_validate(target.values)
    parent_ids = (
        {s.step_id for s in AgentState.model_validate(parent.values).steps}
        if parent is not None and parent.values
        else set()
    )
    new_steps = [s for s in state.steps if s.step_id not in parent_ids]
    if not new_steps:
        raise InvalidReview("Choose a checkpoint listed in the run's steps")
    as_node = new_steps[-1].node
    if as_node in NOT_FORKABLE:
        raise InvalidReview(f"Can't rewind to the {as_node} step")

    values = validate_rewind_patch(patch)
    if ("pinned_doc_ids" in values or "excluded_doc_ids" in values) and state.candidate_chunks:
        values["merged_chunks"] = select_chunks(
            state.candidate_chunks,
            state.configs,
            pinned_doc_ids=values.get("pinned_doc_ids", state.pinned_doc_ids),
            excluded_doc_ids=values.get("excluded_doc_ids", state.excluded_doc_ids),
        )
    values.update(
        {
            "steps": [s.model_copy(update={"review_action": "rewound"}) for s in new_steps],
            "revision_count": 0,
            "review_instruction": None,
            "verification": None,
            "status": "running",
        }
    )
    return values, as_node
