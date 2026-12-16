"""LangGraph checkpointer: `PostgresSaver` on a psycopg pool whose search_path is `agent`.

The checkpoint tables (`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`,
`checkpoint_migrations`) are created by `PostgresSaver.setup()` inside the `agent` schema, which
the platform baseline migration creates. Deserialization is restricted to an explicit allowlist
of our own state types (plus LangGraph's built-in safe types).
"""

from functools import lru_cache

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from psycopg import Connection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import ConnectionPool
from sqlalchemy.engine import make_url

from knowledge_assistant.agent_workflow.models import CategoryConfig, Citation, Finding
from knowledge_assistant.agent_workflow.state import (
    AgentState,
    ChunkRef,
    StepRecord,
    Verification,
)
from knowledge_assistant.identity import AccessContext
from knowledge_assistant.platform import get_settings
from knowledge_assistant.retrieval import (
    Category,
    DateFilter,
    DateKind,
    Format,
    LinkType,
    PersonFilter,
    RelatedFilter,
    Role,
    SearchFilters,
    Sensitivity,
    SubType,
)

AGENT_SCHEMA = "agent"
POOL_MAX_SIZE = 5

CHECKPOINT_TYPES: tuple[type, ...] = (
    AgentState,
    AccessContext,
    SearchFilters,
    PersonFilter,
    DateFilter,
    RelatedFilter,
    CategoryConfig,
    Finding,
    Citation,
    ChunkRef,
    StepRecord,
    Verification,
    Category,
    SubType,
    Role,
    DateKind,
    LinkType,
    Format,
    Sensitivity,
)


def checkpoint_serializer() -> JsonPlusSerializer:
    return JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_TYPES)


def libpq_conninfo(database_url: str) -> str:
    """SQLAlchemy URL (`postgresql+psycopg://…`) → libpq URL psycopg understands."""
    return make_url(database_url).set(drivername="postgresql").render_as_string(hide_password=False)


def create_pool(database_url: str) -> ConnectionPool[Connection[DictRow]]:
    """Autocommit pool (PostgresSaver needs it) pinned to the `agent` schema."""
    return ConnectionPool(
        libpq_conninfo(database_url),
        connection_class=Connection[DictRow],
        max_size=POOL_MAX_SIZE,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
            "options": f"-c search_path={AGENT_SCHEMA}",
        },
        open=True,
    )


def create_checkpointer(pool: ConnectionPool[Connection[DictRow]]) -> PostgresSaver:
    """Build the saver and create/migrate its tables (idempotent)."""
    with pool.connection() as conn:
        conn.execute("CREATE SCHEMA IF NOT EXISTS agent")
    saver = PostgresSaver(pool, serde=checkpoint_serializer())
    saver.setup()
    return saver


@lru_cache(maxsize=1)
def get_checkpointer() -> PostgresSaver:
    """Process-wide checkpointer for `DATABASE_URL`, so runs survive app restarts."""
    return create_checkpointer(create_pool(get_settings().database_url.get_secret_value()))
