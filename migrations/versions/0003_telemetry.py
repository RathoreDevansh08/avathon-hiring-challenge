"""telemetry: event tables and analytics views

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-15

Event tables carry no foreign keys: the buffered writer flushes rows in batches, so an
`llm_calls` row may land before the `traces` row it belongs to. `trace_id` is indexed instead.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TABLES = (
    """
    CREATE TABLE IF NOT EXISTS telemetry.traces (
        trace_id    uuid PRIMARY KEY,
        name        text NOT NULL,
        user_id     text,
        session_id  text,
        started_at  timestamptz NOT NULL,
        ended_at    timestamptz NOT NULL,
        status      text NOT NULL CHECK (status IN ('ok', 'error')),
        attrs       jsonb NOT NULL DEFAULT '{}'::jsonb
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS telemetry.llm_calls (
        id             bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        trace_id       uuid,
        span_id        uuid,
        module         text NOT NULL,
        node           text,
        provider       text NOT NULL,
        model          text NOT NULL,
        tier           text NOT NULL,
        temperature    real NOT NULL,
        max_tokens     integer NOT NULL,
        input_tokens   integer NOT NULL DEFAULT 0,
        output_tokens  integer NOT NULL DEFAULT 0,
        latency_ms     double precision NOT NULL,
        status         text NOT NULL CHECK (status IN ('ok', 'error')),
        error          text,
        prompt_hash    text NOT NULL,
        prompt_text    text,
        response_text  text,
        created_at     timestamptz NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS telemetry.retrieval_events (
        id                   bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        trace_id             uuid,
        query                text NOT NULL,
        mode                 text NOT NULL,
        filters              jsonb NOT NULL DEFAULT '{}'::jsonb,
        k                    integer NOT NULL,
        graph_expand         boolean NOT NULL DEFAULT false,
        rerank               boolean NOT NULL DEFAULT false,
        returned_doc_ids     text[] NOT NULL DEFAULT '{}',
        scores               real[] NOT NULL DEFAULT '{}',
        latency_ms_by_stage  jsonb NOT NULL DEFAULT '{}'::jsonb,
        created_at           timestamptz NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS telemetry.agent_steps (
        id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        trace_id        uuid,
        thread_id       text NOT NULL,
        checkpoint_id   text,
        node            text NOT NULL,
        category        text,
        hyperparams     jsonb NOT NULL DEFAULT '{}'::jsonb,
        input_summary   jsonb NOT NULL DEFAULT '{}'::jsonb,
        output_summary  jsonb NOT NULL DEFAULT '{}'::jsonb,
        review_action   text NOT NULL DEFAULT 'auto'
            CHECK (review_action IN ('auto', 'approved', 'edited', 'rejected', 'rewound')),
        latency_ms      double precision NOT NULL DEFAULT 0,
        created_at      timestamptz NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS telemetry.feedback (
        id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        trace_id    uuid NOT NULL,
        user_id     text NOT NULL,
        rating      smallint NOT NULL CHECK (rating IN (-1, 1)),
        comment     text NOT NULL DEFAULT '',
        created_at  timestamptz NOT NULL DEFAULT now()
    )
    """,
)

INDEXES = (
    "CREATE INDEX IF NOT EXISTS ix_traces_started_at ON telemetry.traces (started_at)",
    "CREATE INDEX IF NOT EXISTS ix_llm_calls_trace_id ON telemetry.llm_calls (trace_id)",
    "CREATE INDEX IF NOT EXISTS ix_llm_calls_created_at ON telemetry.llm_calls (created_at)",
    "CREATE INDEX IF NOT EXISTS ix_retrieval_events_trace_id "
    "ON telemetry.retrieval_events (trace_id)",
    "CREATE INDEX IF NOT EXISTS ix_retrieval_events_created_at "
    "ON telemetry.retrieval_events (created_at)",
    "CREATE INDEX IF NOT EXISTS ix_agent_steps_trace_id ON telemetry.agent_steps (trace_id)",
    "CREATE INDEX IF NOT EXISTS ix_agent_steps_thread_id ON telemetry.agent_steps (thread_id)",
    "CREATE INDEX IF NOT EXISTS ix_feedback_trace_id ON telemetry.feedback (trace_id)",
)

VIEWS = (
    """
    CREATE OR REPLACE VIEW telemetry.v_llm_usage_daily AS
    SELECT
        date_trunc('day', created_at)::date AS day,
        model,
        module,
        count(*) AS calls,
        count(*) FILTER (WHERE status = 'error') AS errors,
        coalesce(sum(input_tokens), 0) AS input_tokens,
        coalesce(sum(output_tokens), 0) AS output_tokens,
        percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms) AS p50_latency_ms,
        percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95_latency_ms
    FROM telemetry.llm_calls
    GROUP BY 1, 2, 3
    """,
    """
    CREATE OR REPLACE VIEW telemetry.v_retrieval_latency AS
    WITH totals AS (
        SELECT
            mode,
            coalesce(
                (latency_ms_by_stage ->> 'total')::double precision,
                (SELECT sum(value::double precision)
                   FROM jsonb_each_text(latency_ms_by_stage))
            ) AS total_ms
        FROM telemetry.retrieval_events
    )
    SELECT
        mode,
        count(*) AS searches,
        percentile_cont(0.5) WITHIN GROUP (ORDER BY total_ms) AS p50_latency_ms,
        percentile_cont(0.95) WITHIN GROUP (ORDER BY total_ms) AS p95_latency_ms
    FROM totals
    GROUP BY mode
    """,
    """
    CREATE OR REPLACE VIEW telemetry.v_agent_review_actions AS
    SELECT
        node,
        count(*) AS steps,
        count(*) FILTER (WHERE review_action = 'auto') AS auto,
        count(*) FILTER (WHERE review_action = 'approved') AS approved,
        count(*) FILTER (WHERE review_action = 'edited') AS edited,
        count(*) FILTER (WHERE review_action = 'rejected') AS rejected,
        count(*) FILTER (WHERE review_action = 'rewound') AS rewound,
        (count(*) FILTER (WHERE review_action IN ('edited', 'rejected')))::double precision
            / count(*) AS edit_or_reject_rate
    FROM telemetry.agent_steps
    GROUP BY node
    """,
    """
    CREATE OR REPLACE VIEW telemetry.v_error_rate AS
    WITH events AS (
        SELECT date_trunc('day', created_at)::date AS day, 'llm_calls' AS source,
               (status = 'error') AS failed
        FROM telemetry.llm_calls
        UNION ALL
        SELECT date_trunc('day', started_at)::date, 'traces', (status = 'error')
        FROM telemetry.traces
    )
    SELECT
        day,
        source,
        count(*) AS total,
        count(*) FILTER (WHERE failed) AS errors,
        (count(*) FILTER (WHERE failed))::double precision / count(*) AS error_rate
    FROM events
    GROUP BY day, source
    """,
)

VIEW_NAMES = ("v_llm_usage_daily", "v_retrieval_latency", "v_agent_review_actions", "v_error_rate")
TABLE_NAMES = ("traces", "llm_calls", "retrieval_events", "agent_steps", "feedback")


def upgrade() -> None:
    for statement in (*TABLES, *INDEXES, *VIEWS):
        op.execute(statement)


def downgrade() -> None:
    for view in reversed(VIEW_NAMES):
        op.execute(f"DROP VIEW IF EXISTS telemetry.{view}")
    for table in reversed(TABLE_NAMES):
        op.execute(f"DROP TABLE IF EXISTS telemetry.{table}")
