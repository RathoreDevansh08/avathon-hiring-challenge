"""evaluation: runs, per-query results and metric summaries

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-15
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0006"
down_revision: str | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

SCHEMA = "eval"


def upgrade() -> None:
    # The `eval` schema itself is created by 0001 (platform baseline).
    op.create_table(
        "runs",
        sa.Column("run_id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("git_sha", sa.Text(), nullable=False),
        sa.Column(
            "config",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column("judge_model", sa.Text(), nullable=False),
        sa.Column("judge_prompt_version", sa.Text(), nullable=False),
        sa.Column("corpus_hash", sa.Text(), nullable=False),
        schema=SCHEMA,
    )
    op.create_index("ix_runs_started_at", "runs", ["started_at"], schema=SCHEMA)

    op.create_table(
        "query_results",
        sa.Column(
            "run_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey(f"{SCHEMA}.runs.run_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("query_id", sa.Text(), nullable=False),
        sa.Column("variant", sa.Text(), nullable=False),
        sa.Column(
            "retrieved_doc_ids",
            postgresql.ARRAY(sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::text[]"),
        ),
        sa.Column(
            "metrics",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column("answer_text", sa.Text(), nullable=True),
        sa.Column("refused", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("trace_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.PrimaryKeyConstraint("run_id", "query_id", "variant"),
        schema=SCHEMA,
    )
    op.create_index("ix_query_results_trace_id", "query_results", ["trace_id"], schema=SCHEMA)

    op.create_table(
        "metric_summary",
        sa.Column(
            "run_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey(f"{SCHEMA}.runs.run_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("variant", sa.Text(), nullable=False),
        sa.Column("metric", sa.Text(), nullable=False),
        sa.Column("value", sa.Float(), nullable=False),
        sa.PrimaryKeyConstraint("run_id", "variant", "metric"),
        schema=SCHEMA,
    )


def downgrade() -> None:
    op.drop_table("metric_summary", schema=SCHEMA)
    op.drop_index("ix_query_results_trace_id", table_name="query_results", schema=SCHEMA)
    op.drop_table("query_results", schema=SCHEMA)
    op.drop_index("ix_runs_started_at", table_name="runs", schema=SCHEMA)
    op.drop_table("runs", schema=SCHEMA)
