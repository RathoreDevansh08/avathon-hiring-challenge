"""Telemetry against a real Postgres migrated to head (needs `docker compose up -d postgres`)."""

from collections.abc import Iterator
from uuid import UUID, uuid4

import pytest
from sqlalchemy import Engine, create_engine, text

from knowledge_assistant.platform import FakeLLM, Message
from knowledge_assistant.telemetry import (
    AgentStepEvent,
    RetrievalEvent,
    flush,
    instrument,
    record_agent_step,
    record_feedback,
    record_retrieval,
    trace,
)
from knowledge_assistant.telemetry.records import TelemetryRecord
from knowledge_assistant.telemetry.repository import PostgresWriter
from knowledge_assistant.telemetry.sink import TelemetrySink, set_sink

pytestmark = pytest.mark.integration

TABLES = ("traces", "llm_calls", "retrieval_events", "agent_steps", "feedback")
VIEWS = ("v_llm_usage_daily", "v_retrieval_latency", "v_agent_review_actions", "v_error_rate")

COUNT_BY_TRACE = {
    "traces": "SELECT count(*) FROM telemetry.traces WHERE trace_id = :t",
    "llm_calls": "SELECT count(*) FROM telemetry.llm_calls WHERE trace_id = :t",
    "retrieval_events": "SELECT count(*) FROM telemetry.retrieval_events WHERE trace_id = :t",
    "agent_steps": "SELECT count(*) FROM telemetry.agent_steps WHERE trace_id = :t",
    "feedback": "SELECT count(*) FROM telemetry.feedback WHERE trace_id = :t",
}
DELETE_BY_TRACES = (
    "DELETE FROM telemetry.traces WHERE trace_id = ANY(:ids)",
    "DELETE FROM telemetry.llm_calls WHERE trace_id = ANY(:ids)",
    "DELETE FROM telemetry.retrieval_events WHERE trace_id = ANY(:ids)",
    "DELETE FROM telemetry.agent_steps WHERE trace_id = ANY(:ids)",
    "DELETE FROM telemetry.feedback WHERE trace_id = ANY(:ids)",
)
SELECT_VIEW = {
    "v_llm_usage_daily": "SELECT * FROM telemetry.v_llm_usage_daily",
    "v_retrieval_latency": "SELECT * FROM telemetry.v_retrieval_latency",
    "v_agent_review_actions": "SELECT * FROM telemetry.v_agent_review_actions",
    "v_error_rate": "SELECT * FROM telemetry.v_error_rate",
}


@pytest.fixture
def sink(migrated_engine: Engine) -> Iterator[TelemetrySink]:
    sink = TelemetrySink(PostgresWriter(migrated_engine), background=False)
    previous = set_sink(sink)
    try:
        yield sink
    finally:
        set_sink(previous)


@pytest.fixture
def trace_ids(migrated_engine: Engine) -> Iterator[list[UUID]]:
    """Collects the trace ids a test creates and deletes their rows afterwards."""
    ids: list[UUID] = []
    yield ids
    with migrated_engine.begin() as conn:
        for statement in DELETE_BY_TRACES:
            conn.execute(text(statement), {"ids": ids})


def _count(engine: Engine, table: str, trace_id: UUID) -> int:
    with engine.connect() as conn:
        return int(conn.execute(text(COUNT_BY_TRACE[table]), {"t": trace_id}).scalar_one())


def test_migration_creates_tables_and_views(migrated_engine: Engine) -> None:
    with migrated_engine.connect() as conn:
        names = set(
            conn.execute(
                text(
                    "SELECT table_name FROM information_schema.tables "
                    "WHERE table_schema = 'telemetry'"
                )
            ).scalars()
        )

    assert set(TABLES) | set(VIEWS) <= names


def test_one_agent_run_writes_all_events_under_one_trace(
    migrated_engine: Engine, sink: TelemetrySink, trace_ids: list[UUID]
) -> None:
    llm = instrument(FakeLLM({"question": "answer"}), module="agent_workflow")
    with trace("agent.run", user_id="u1", session_id="s1") as root:
        trace_ids.append(root.trace_id)
        with trace("retrieval.search"):
            record_retrieval(
                RetrievalEvent(
                    query="question",
                    mode="hybrid",
                    filters={"sub_type": ["email"]},
                    k=5,
                    returned_doc_ids=["d1", "d2"],
                    scores=[0.9, 0.4],
                    latency_ms_by_stage={"fts": 2.0, "semantic": 5.0},
                )
            )
        with trace("agent.synthesize"):
            llm.complete(
                [Message(role="user", content="the question")],
                tier="smart",
                temperature=0.2,
                max_tokens=64,
            )
            record_agent_step(
                AgentStepEvent(thread_id="t1", node="synthesize", review_action="approved")
            )
    record_feedback(root.trace_id, "u1", 1, "useful")
    flush()

    assert sink.pending == 0
    for table in TABLES:
        assert _count(migrated_engine, table, root.trace_id) == 1, table

    with migrated_engine.connect() as conn:
        call = conn.execute(
            text(
                "SELECT module, node, model, tier, status, prompt_hash, prompt_text, "
                "response_text FROM telemetry.llm_calls WHERE trace_id = :t"
            ),
            {"t": root.trace_id},
        ).one()
        event = conn.execute(
            text(
                "SELECT returned_doc_ids, filters FROM telemetry.retrieval_events "
                "WHERE trace_id = :t"
            ),
            {"t": root.trace_id},
        ).one()

    assert call.module == "agent_workflow"
    assert call.node == "agent.synthesize"
    assert call.tier == "smart"
    assert call.status == "ok"
    assert len(call.prompt_hash) == 64
    assert call.prompt_text is None
    assert call.response_text is None
    assert event.returned_doc_ids == ["d1", "d2"]
    assert event.filters == {"sub_type": ["email"]}


def test_analytics_views_return_rows(
    migrated_engine: Engine, sink: TelemetrySink, trace_ids: list[UUID]
) -> None:
    llm = instrument(FakeLLM(), module="evaluation")
    with trace("agent.run") as root:
        trace_ids.append(root.trace_id)
        llm.complete([Message(role="user", content="q")], tier="fast", temperature=0, max_tokens=8)
        record_retrieval(RetrievalEvent(query="q", mode="fts", k=5))
        record_agent_step(AgentStepEvent(thread_id="t", node="verify", review_action="edited"))
    flush()

    with migrated_engine.connect() as conn:
        for view in VIEWS:
            rows = conn.execute(text(SELECT_VIEW[view])).all()
            assert rows, view


def test_events_survive_a_database_outage(migrated_engine: Engine, trace_ids: list[UUID]) -> None:
    down = create_engine("postgresql+psycopg://ka:ka@127.0.0.1:1/ka", pool_pre_ping=False)
    current = {"engine": down}
    sink = TelemetrySink(PostgresWriter(lambda: current["engine"]), background=False)
    previous = set_sink(sink)
    try:
        trace_id = uuid4()
        trace_ids.append(trace_id)
        record_feedback(trace_id, "u1", -1, "slow")

        flush(timeout_s=2)
        assert sink.pending == 1
        assert _count(migrated_engine, "feedback", trace_id) == 0

        current["engine"] = migrated_engine
        flush()
        assert sink.pending == 0
        assert _count(migrated_engine, "feedback", trace_id) == 1
    finally:
        set_sink(previous)
        down.dispose()


def test_rejected_rows_do_not_block_the_queue(
    migrated_engine: Engine, sink: TelemetrySink, trace_ids: list[UUID]
) -> None:
    trace_id = uuid4()
    trace_ids.append(trace_id)
    bad = TelemetryRecord(
        "feedback",
        {"trace_id": trace_id, "user_id": "u1", "rating": 7, "comment": "", "created_at": None},
    )
    sink.emit(bad)
    flush()

    assert sink.pending == 0
    assert sink.rejected_events == 1
