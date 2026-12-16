"""Persistence for eval runs (schema `eval`, migration 0006). The only DB code in the module."""

from collections.abc import Mapping
from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Engine,
    Float,
    MetaData,
    Table,
    Text,
    insert,
    select,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.dialects.postgresql import UUID as PG_UUID

from knowledge_assistant.evaluation.models import QueryResult, RunSummary
from knowledge_assistant.evaluation.targets import evaluate_targets

_metadata = MetaData(schema="eval")

runs = Table(
    "runs",
    _metadata,
    Column("run_id", PG_UUID(as_uuid=True), primary_key=True),
    Column("started_at", DateTime(timezone=True), nullable=False),
    Column("git_sha", Text, nullable=False),
    Column("config", JSONB, nullable=False),
    Column("judge_model", Text, nullable=False),
    Column("judge_prompt_version", Text, nullable=False),
    Column("corpus_hash", Text, nullable=False),
)

query_results = Table(
    "query_results",
    _metadata,
    Column("run_id", PG_UUID(as_uuid=True), primary_key=True),
    Column("query_id", Text, primary_key=True),
    Column("variant", Text, primary_key=True),
    Column("retrieved_doc_ids", ARRAY(Text), nullable=False),
    Column("metrics", JSONB, nullable=False),
    Column("answer_text", Text),
    Column("refused", Boolean, nullable=False),
    Column("trace_id", PG_UUID(as_uuid=True)),
)

metric_summary = Table(
    "metric_summary",
    _metadata,
    Column("run_id", PG_UUID(as_uuid=True), primary_key=True),
    Column("variant", Text, primary_key=True),
    Column("metric", Text, primary_key=True),
    Column("value", Float, nullable=False),
)


class EvalRepository:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def save_run(self, run: RunSummary, *, started_at: datetime, config: Mapping[str, Any]) -> None:
        """Insert the run, its per-query results and metric summary in one transaction."""
        result_rows = [
            {
                "run_id": run.run_id,
                "query_id": result.query_id,
                "variant": result.variant,
                "retrieved_doc_ids": result.retrieved_doc_ids,
                "metrics": result.metrics,
                "answer_text": result.answer_text,
                "refused": result.refused,
                "trace_id": result.trace_id,
            }
            for result in run.results
        ]
        summary_rows = [
            {"run_id": run.run_id, "variant": variant, "metric": metric, "value": value}
            for variant, values in run.metrics.items()
            for metric, value in values.items()
        ]
        with self._engine.begin() as conn:
            conn.execute(
                insert(runs).values(
                    run_id=run.run_id,
                    started_at=started_at,
                    git_sha=run.git_sha,
                    config=dict(config),
                    judge_model=run.judge_model,
                    judge_prompt_version=run.judge_prompt_version,
                    corpus_hash=run.corpus_hash,
                )
            )
            if result_rows:
                conn.execute(insert(query_results), result_rows)
            if summary_rows:
                conn.execute(insert(metric_summary), summary_rows)

    def latest_run_id(self, *, before: UUID | None = None) -> UUID | None:
        """Newest run id, or the newest one started before run `before`."""
        stmt = select(runs.c.run_id).order_by(runs.c.started_at.desc()).limit(1)
        if before is not None:
            anchor = select(runs.c.started_at).where(runs.c.run_id == before).scalar_subquery()
            stmt = stmt.where(runs.c.started_at < anchor)
        with self._engine.connect() as conn:
            run_id: UUID | None = conn.execute(stmt).scalar_one_or_none()
        return run_id

    def load_run(self, run_id: UUID) -> RunSummary | None:
        with self._engine.connect() as conn:
            head = conn.execute(select(runs).where(runs.c.run_id == run_id)).one_or_none()
            if head is None:
                return None
            result_rows = conn.execute(
                select(query_results)
                .where(query_results.c.run_id == run_id)
                .order_by(query_results.c.query_id, query_results.c.variant)
            ).all()
            summary_rows = conn.execute(
                select(metric_summary).where(metric_summary.c.run_id == run_id)
            ).all()

        metrics: dict[str, dict[str, float]] = {}
        for row in summary_rows:
            metrics.setdefault(row.variant, {})[row.metric] = float(row.value)
        results = [
            QueryResult(
                query_id=row.query_id,
                variant=row.variant,
                retrieved_doc_ids=list(row.retrieved_doc_ids),
                metrics={key: float(value) for key, value in row.metrics.items()},
                answer_text=row.answer_text,
                refused=row.refused,
                trace_id=row.trace_id,
            )
            for row in result_rows
        ]
        return RunSummary(
            run_id=head.run_id,
            started_on=head.started_at.date(),
            git_sha=head.git_sha,
            corpus_hash=head.corpus_hash,
            judge_model=head.judge_model,
            judge_prompt_version=head.judge_prompt_version,
            metrics=metrics,
            targets_met=evaluate_targets(metrics),
            results=results,
        )

    def load_latest(self) -> RunSummary | None:
        run_id = self.latest_run_id()
        return self.load_run(run_id) if run_id else None

    def load_previous(self, run_id: UUID) -> RunSummary | None:
        previous_id = self.latest_run_id(before=run_id)
        return self.load_run(previous_id) if previous_id else None
