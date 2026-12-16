from datetime import UTC, datetime

from knowledge_assistant.agent_workflow import PendingReview, RunView, StepView
from knowledge_assistant.retrieval import Category, GraphPath, GraphResult, MatchInfo, Role
from knowledge_assistant.ui.components.search import related_items
from knowledge_assistant.ui.components.uploads import MAX_BYTES, validate_upload
from knowledge_assistant.ui.formatting import (
    cited_numbers,
    match_explainer,
    people_summary,
    snippet_markdown,
    timeline,
)

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)


def _step(node: str, ms: float = 10.0) -> StepView:
    return StepView.model_validate(
        {
            "checkpoint_id": f"cp-{node}",
            "node": node,
            "started_at": T0,
            "latency_ms": ms,
            "summary": f"{node} done",
        }
    )


def test_people_summary_names_small_roles_and_counts_big_ones() -> None:
    people = {
        Role.ORGANIZER: ["Priya"],
        Role.ATTENDEE: ["A", "B", "C", "D"],
        Role.ABSENTEE: [],
    }
    assert people_summary(people) == "organizer Priya · 4 attendees"


def test_match_explainer_lists_every_signal() -> None:
    match = MatchInfo(
        fts_rank=0.42, vector_sim=0.81, graph_path="Voltix <- PARTY <- ENT-CON-003", rerank=0.9
    )
    assert match_explainer(match) == (
        "matched: text 0.42 + semantic 0.81 + graph via Voltix <- PARTY <- ENT-CON-003"
        " · rerank 0.90"
    )
    assert match_explainer(MatchInfo()) == "matched: filters only"


def test_snippet_keeps_highlights_and_drops_other_markup() -> None:
    rendered = snippet_markdown("the <b>inverter</b> firmware <script>x</script>[link](y)")
    assert "**inverter**" in rendered
    assert "<script>" not in rendered
    assert "\\[link\\]\\(y\\)" in rendered


def test_timeline_marks_done_review_skipped_and_pending_nodes() -> None:
    run = RunView(
        thread_id="t1",
        state="awaiting_review",
        hitl_mode="manual",
        query="q",
        categories=[Category.ENTERPRISE],
        pending=PendingReview(point="plan", payload={}, editable_fields=["categories"]),
        steps=[_step("guardrail"), _step("understand_query")],
    )

    rows = {r.node: r.status for r in timeline(run)}

    assert rows["guardrail"] == "done"
    assert rows["understand_query"] == "review"
    assert rows["collaboration_agent"] == "skipped"
    assert rows["enterprise_agent"] == "pending"
    assert rows["verify"] == "pending"


def test_timeline_shows_the_running_node() -> None:
    run = RunView(
        thread_id="t1", state="running", hitl_mode="auto", query="q", steps=[_step("guardrail")]
    )
    statuses = [r.status for r in timeline(run)]
    assert statuses[:3] == ["done", "running", "pending"]


def test_refused_run_shows_only_guardrail_and_refuse() -> None:
    run = RunView(
        thread_id="t1",
        state="refused",
        hitl_mode="manual",
        query="q",
        steps=[_step("guardrail"), _step("refuse")],
    )
    assert [r.node for r in timeline(run)] == ["guardrail", "refuse"]


def test_cited_numbers_in_first_appearance_order() -> None:
    assert cited_numbers("A [2] and B [1][2], then [3].") == [2, 1, 3]


def test_related_items_merge_ids_paths_and_titles() -> None:
    result = GraphResult(
        template="related_docs",
        doc_ids=["D1", "D2"],
        paths=[GraphPath(doc_id="D2", path="X -> REFERENCES -> D2", hops=1, score=0.5)],
        rows=[{"doc_id": "D1", "title": "First"}],
    )
    assert related_items(result) == [("D1", "First", ""), ("D2", "D2", "X -> REFERENCES -> D2")]


def test_upload_validation() -> None:
    assert validate_upload("notes.md", 10) is None
    assert validate_upload("Report.PDF", 10) is None
    assert validate_upload("evil.exe", 10) is not None
    assert validate_upload("big.pdf", MAX_BYTES + 1) is not None
    assert validate_upload("empty.txt", 0) is not None
