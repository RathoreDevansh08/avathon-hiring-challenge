"""SQL for the `telemetry` schema. The only place in this module that touches the database."""

from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import Any

from sqlalchemy import (
    REAL,
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Engine,
    Float,
    Integer,
    MetaData,
    SmallInteger,
    Table,
    Text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import DataError, IntegrityError

from knowledge_assistant.platform import get_engine
from knowledge_assistant.telemetry.records import BatchRejected, TableName, TelemetryRecord

SCHEMA = "telemetry"
metadata = MetaData(schema=SCHEMA)

# Mirrors migrations/versions/0003_telemetry.py (the migration is the source of truth).
traces = Table(
    "traces",
    metadata,
    Column("trace_id", UUID(as_uuid=True), primary_key=True),
    Column("name", Text, nullable=False),
    Column("user_id", Text),
    Column("session_id", Text),
    Column("started_at", DateTime(timezone=True), nullable=False),
    Column("ended_at", DateTime(timezone=True), nullable=False),
    Column("status", Text, nullable=False),
    Column("attrs", JSONB, nullable=False),
)

llm_calls = Table(
    "llm_calls",
    metadata,
    Column("id", BigInteger, primary_key=True),
    Column("trace_id", UUID(as_uuid=True)),
    Column("span_id", UUID(as_uuid=True)),
    Column("module", Text, nullable=False),
    Column("node", Text),
    Column("provider", Text, nullable=False),
    Column("model", Text, nullable=False),
    Column("tier", Text, nullable=False),
    Column("temperature", REAL, nullable=False),
    Column("max_tokens", Integer, nullable=False),
    Column("input_tokens", Integer, nullable=False),
    Column("output_tokens", Integer, nullable=False),
    Column("latency_ms", Float, nullable=False),
    Column("status", Text, nullable=False),
    Column("error", Text),
    Column("prompt_hash", Text, nullable=False),
    Column("prompt_text", Text),
    Column("response_text", Text),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

retrieval_events = Table(
    "retrieval_events",
    metadata,
    Column("id", BigInteger, primary_key=True),
    Column("trace_id", UUID(as_uuid=True)),
    Column("query", Text, nullable=False),
    Column("mode", Text, nullable=False),
    Column("filters", JSONB, nullable=False),
    Column("k", Integer, nullable=False),
    Column("graph_expand", Boolean, nullable=False),
    Column("rerank", Boolean, nullable=False),
    Column("returned_doc_ids", ARRAY(Text), nullable=False),
    Column("scores", ARRAY(REAL), nullable=False),
    Column("latency_ms_by_stage", JSONB, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

agent_steps = Table(
    "agent_steps",
    metadata,
    Column("id", BigInteger, primary_key=True),
    Column("trace_id", UUID(as_uuid=True)),
    Column("thread_id", Text, nullable=False),
    Column("checkpoint_id", Text),
    Column("node", Text, nullable=False),
    Column("category", Text),
    Column("hyperparams", JSONB, nullable=False),
    Column("input_summary", JSONB, nullable=False),
    Column("output_summary", JSONB, nullable=False),
    Column("review_action", Text, nullable=False),
    Column("latency_ms", Float, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

feedback = Table(
    "feedback",
    metadata,
    Column("id", BigInteger, primary_key=True),
    Column("trace_id", UUID(as_uuid=True), nullable=False),
    Column("user_id", Text, nullable=False),
    Column("rating", SmallInteger, nullable=False),
    Column("comment", Text, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

TABLES: dict[TableName, Table] = {
    "traces": traces,
    "llm_calls": llm_calls,
    "retrieval_events": retrieval_events,
    "agent_steps": agent_steps,
    "feedback": feedback,
}


class PostgresWriter:
    """Writes a batch of records in one transaction (one multi-row INSERT per table)."""

    def __init__(self, engine: Engine | Callable[[], Engine] = get_engine) -> None:
        self._engine = engine

    def __call__(self, batch: Sequence[TelemetryRecord]) -> None:
        if not batch:
            return
        rows: dict[TableName, list[dict[str, Any]]] = defaultdict(list)
        for record in batch:
            rows[record.table].append(dict(record.values))
        engine = self._engine if isinstance(self._engine, Engine) else self._engine()
        try:
            with engine.begin() as conn:
                for table_name, values in rows.items():
                    statement = pg_insert(TABLES[table_name])
                    if table_name == "traces":
                        statement = statement.on_conflict_do_nothing(index_elements=["trace_id"])
                    conn.execute(statement, values)
        except (IntegrityError, DataError) as exc:
            raise BatchRejected(f"{type(exc).__name__} on telemetry batch") from exc
