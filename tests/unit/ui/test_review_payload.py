"""The source-review panel reads the payload shape agent_workflow actually sends at HITL#2."""

from knowledge_assistant.agent_workflow import PendingReview
from knowledge_assistant.ui.components.agent_panel import _payload_sources


def test_sources_come_from_the_agents_candidates_one_entry_per_doc() -> None:
    pending = PendingReview(
        point="sources",
        payload={
            "candidates": [
                {"chunk_id": "c1", "doc_id": "ENT-CON-001", "title": "Voltix contract"},
                {"chunk_id": "c2", "doc_id": "ENT-CON-001", "title": "Voltix contract"},
                {"chunk_id": "c3", "doc_id": "COL-MTG-002", "title": "Renewal sync"},
            ],
            "findings": [],
            "pinned_doc_ids": [],
            "excluded_doc_ids": [],
        },
        editable_fields=["pinned_doc_ids", "excluded_doc_ids"],
    )

    assert _payload_sources(pending) == [
        {"doc_id": "ENT-CON-001", "title": "Voltix contract"},
        {"doc_id": "COL-MTG-002", "title": "Renewal sync"},
    ]
