from datetime import datetime
from typing import Any
from uuid import uuid4

import pytest

from knowledge_assistant.telemetry import (
    AgentStepEvent,
    RetrievalEvent,
    TelemetrySink,
    flush,
    record_agent_step,
    record_feedback,
    record_retrieval,
    trace,
)
from knowledge_assistant.telemetry.records import TelemetryRecord
from knowledge_assistant.telemetry.sink import get_sink


def _rows(written: list[TelemetryRecord], table: str) -> list[dict[str, Any]]:
    return [dict(r.values) for r in written if r.table == table]


def test_root_trace_writes_one_traces_row(
    memory_sink: TelemetrySink, written: list[TelemetryRecord]
) -> None:
    with (
        trace("agent.run", user_id="u1", session_id="s1", attrs={"q": "hi"}) as root,
        trace("retrieval.search"),
        trace("retrieval.rerank"),
    ):
        pass
    memory_sink.flush()

    rows = _rows(written, "traces")
    assert len(rows) == 1
    row = rows[0]
    assert row["trace_id"] == root.trace_id
    assert row["name"] == "agent.run"
    assert row["user_id"] == "u1"
    assert row["session_id"] == "s1"
    assert row["status"] == "ok"
    assert row["attrs"]["q"] == "hi"
    assert row["attrs"]["duration_ms"] >= 0
    assert isinstance(row["started_at"], datetime)
    assert row["ended_at"] >= row["started_at"]


def test_failed_trace_is_recorded_with_error_status(written: list[TelemetryRecord]) -> None:
    with pytest.raises(KeyError), trace("agent.run"):
        raise KeyError("missing")
    flush()

    (row,) = _rows(written, "traces")
    assert row["status"] == "error"
    assert row["attrs"]["error"] == "KeyError"


def test_unserializable_attrs_are_stringified(written: list[TelemetryRecord]) -> None:
    marker = object()
    with trace("search", attrs={"obj": marker}):
        pass
    flush()

    (row,) = _rows(written, "traces")
    assert row["attrs"]["obj"] == str(marker)


def test_record_retrieval_carries_the_active_trace(written: list[TelemetryRecord]) -> None:
    event = RetrievalEvent(
        query="q",
        mode="hybrid",
        filters={"sub_type": ["email"]},
        k=5,
        rerank=True,
        returned_doc_ids=["d1", "d2"],
        scores=[0.9, 0.5],
        latency_ms_by_stage={"fts": 3.0, "rerank": 4.0},
    )
    with trace("retrieval.search") as ctx:
        record_retrieval(event)
    flush()

    (row,) = _rows(written, "retrieval_events")
    assert row["trace_id"] == ctx.trace_id
    assert row["mode"] == "hybrid"
    assert row["filters"] == {"sub_type": ["email"]}
    assert row["returned_doc_ids"] == ["d1", "d2"]
    assert row["scores"] == [0.9, 0.5]
    assert row["latency_ms_by_stage"] == {"fts": 3.0, "rerank": 4.0}


def test_record_retrieval_outside_a_trace_has_no_trace_id(
    written: list[TelemetryRecord],
) -> None:
    record_retrieval(RetrievalEvent(query="q", mode="fts", k=10))
    flush()

    (row,) = _rows(written, "retrieval_events")
    assert row["trace_id"] is None


def test_record_agent_step(written: list[TelemetryRecord]) -> None:
    event = AgentStepEvent(
        thread_id="t1",
        node="synthesize",
        category="enterprise",
        hyperparams={"k": 8},
        output_summary={"citations": 3},
        review_action="edited",
        latency_ms=12.5,
    )
    with trace("agent.run") as ctx:
        record_agent_step(event)
    flush()

    (row,) = _rows(written, "agent_steps")
    assert row["trace_id"] == ctx.trace_id
    assert row["node"] == "synthesize"
    assert row["review_action"] == "edited"
    assert row["hyperparams"] == {"k": 8}
    assert row["latency_ms"] == 12.5


def test_record_feedback(written: list[TelemetryRecord]) -> None:
    trace_id = uuid4()
    record_feedback(trace_id, "u1", 1, "great")
    flush()

    (row,) = _rows(written, "feedback")
    assert row == {
        "trace_id": trace_id,
        "user_id": "u1",
        "rating": 1,
        "comment": "great",
        "created_at": row["created_at"],
    }


def test_invalid_feedback_is_swallowed_not_raised(written: list[TelemetryRecord]) -> None:
    out_of_range: Any = 5
    record_feedback(uuid4(), "u1", out_of_range, "")
    flush()

    assert _rows(written, "feedback") == []


def test_recording_never_raises_when_the_sink_is_broken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken_sink() -> TelemetrySink:
        raise RuntimeError("no sink")

    monkeypatch.setattr("knowledge_assistant.telemetry.api.get_sink", broken_sink)

    record_retrieval(RetrievalEvent(query="q", mode="fts", k=1))
    record_feedback(uuid4(), "u1", -1)
    with trace("agent.run"):
        pass


def test_write_failure_does_not_reach_the_caller(memory_sink: TelemetrySink) -> None:
    def failing_writer(batch: object) -> None:
        raise ConnectionError("db down")

    vars(memory_sink)["_writer"] = failing_writer
    record_retrieval(RetrievalEvent(query="q", mode="fts", k=1))
    flush(timeout_s=0.1)

    assert memory_sink.pending == 1


def test_get_sink_returns_the_installed_sink(memory_sink: TelemetrySink) -> None:
    assert get_sink() is memory_sink
