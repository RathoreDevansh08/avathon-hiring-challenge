"""Report rendering and files."""

import csv
from datetime import date
from pathlib import Path
from uuid import UUID

from knowledge_assistant.evaluation.models import QueryResult, RetrievalVariant, RunSummary
from knowledge_assistant.evaluation.report import (
    category_breakdown,
    quality_score,
    query_category,
    render_markdown,
    worst_queries,
    write_report,
)
from knowledge_assistant.evaluation.targets import evaluate_targets

RUN_ID = UUID("00000000-0000-0000-0000-000000000001")
PREV_ID = UUID("00000000-0000-0000-0000-000000000002")
TRACE = UUID("00000000-0000-0000-0000-0000000000aa")


def _result(
    query_id: str, variant: RetrievalVariant = "hybrid+graph", **metrics: float
) -> QueryResult:
    return QueryResult(
        query_id=query_id,
        variant=variant,
        retrieved_doc_ids=["D1"],
        metrics=metrics,
        trace_id=TRACE,
    )


def _run(run_id: UUID = RUN_ID, judge: str = "fake:judge", mrr: float = 0.8) -> RunSummary:
    metrics = {
        "hybrid": {"precision@5": 0.4, "mrr": 0.6},
        "hybrid+graph": {"precision@5": 0.6, "mrr": mrr, "acl_violations": 0.0},
    }
    return RunSummary(
        run_id=run_id,
        started_on=date(2026, 12, 15),
        git_sha="abc123",
        corpus_hash="c0ffee",
        judge_model=judge,
        judge_prompt_version="judge-v1",
        metrics=metrics,
        targets_met=evaluate_targets(metrics),
        results=[
            _result("GQ-ENT-01", mrr=1.0, faithfulness=1.0),
            _result("GQ-ENT-02", mrr=0.5, faithfulness=0.5),
            _result("GQ-COL-01", mrr=0.0),
            _result("GQ-COL-02", false_refusal_rate=1.0),
            _result("GQ-OOS-01", refusal_accuracy=1.0),
            _result("GQ-ENT-01", variant="hybrid", mrr=0.5),
        ],
    )


def test_query_category_from_id() -> None:
    assert query_category("GQ-ENT-04") == "ENT"
    assert query_category("GQ-xs-1") == "XS"
    assert query_category("plain") == "OTHER"


def test_quality_score_and_worst_queries() -> None:
    rows = [r for r in _run().results if r.variant == "hybrid+graph"]

    assert quality_score(rows[0]) == 1.0
    assert quality_score(rows[1]) == 0.5
    assert quality_score(rows[3]) == 0.0  # false refusal
    assert quality_score(rows[4]) is None  # probe: no quality metrics
    assert [r.query_id for r in worst_queries(rows, n=3)] == ["GQ-COL-01", "GQ-COL-02", "GQ-ENT-02"]


def test_category_breakdown_means() -> None:
    rows = [r for r in _run().results if r.variant == "hybrid+graph"]

    breakdown = category_breakdown(rows)

    assert breakdown["ENT"]["mrr"] == 0.75
    assert breakdown["ENT"]["queries"] == 2.0
    assert breakdown["COL"]["mrr"] == 0.0
    assert breakdown["OOS"]["mrr"] is None


def test_markdown_has_provenance_targets_and_delta() -> None:
    text = render_markdown(_run(), previous=_run(PREV_ID, judge="other:judge", mrr=0.7))

    assert "`abc123`" in text and "`c0ffee`" in text
    assert "`fake:judge` (prompt `judge-v1`)" in text
    assert "| precision@5 | >= 0.6 | 0.600 | PASS |" in text
    assert "| recall@10 | >= 0.8 | – | FAIL |" in text
    assert "| mrr | 0.700 | 0.800 | +0.100 |" in text
    assert "**Judge changed**" in text
    assert str(TRACE) in text


def test_markdown_without_previous_run() -> None:
    assert "No previous run." in render_markdown(_run())


def test_write_report_creates_markdown_and_csvs(tmp_path: Path) -> None:
    path = write_report(_run(), tmp_path / "reports")

    assert path == tmp_path / "reports" / f"eval-{RUN_ID}.md"
    with (tmp_path / "reports" / f"eval-{RUN_ID}-metrics.csv").open(encoding="utf-8") as fh:
        metric_rows = list(csv.reader(fh))
    assert metric_rows[0] == ["run_id", "variant", "metric", "value"]
    assert [str(RUN_ID), "hybrid", "mrr", "0.6"] in metric_rows
    with (tmp_path / "reports" / f"eval-{RUN_ID}-queries.csv").open(encoding="utf-8") as fh:
        query_rows = list(csv.reader(fh))
    assert query_rows[0][:6] == [
        "query_id",
        "category",
        "variant",
        "refused",
        "trace_id",
        "retrieved",
    ]
    assert len(query_rows) == 7
