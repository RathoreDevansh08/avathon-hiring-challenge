import pytest
from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import Engine, text

from knowledge_assistant.platform import session_scope

pytestmark = pytest.mark.integration

EXPECTED_EXTENSIONS = {"vector", "pg_trgm", "citext"}
EXPECTED_SCHEMAS = {"identity", "docs", "telemetry", "sessions", "eval", "agent"}


def _extensions(engine: Engine) -> set[str]:
    with engine.connect() as conn:
        return set(conn.execute(text("SELECT extname FROM pg_extension")).scalars())


def _schemas(engine: Engine) -> set[str]:
    with engine.connect() as conn:
        return set(
            conn.execute(text("SELECT schema_name FROM information_schema.schemata")).scalars()
        )


def _current_revision(engine: Engine) -> str | None:
    with engine.connect() as conn:
        return MigrationContext.configure(conn).get_current_revision()


def test_baseline_creates_extensions_and_module_schemas(migrated_engine: Engine) -> None:
    assert _extensions(migrated_engine) >= EXPECTED_EXTENSIONS
    assert _schemas(migrated_engine) >= EXPECTED_SCHEMAS


def test_upgrading_again_is_a_no_op(migrated_engine: Engine, alembic_config: Config) -> None:
    before = _current_revision(migrated_engine)

    command.upgrade(alembic_config, "head")

    head = ScriptDirectory.from_config(alembic_config).get_current_head()
    assert _current_revision(migrated_engine) == before == head


def test_downgrade_to_base_removes_schemas_and_upgrade_restores_them(
    migrated_engine: Engine, alembic_config: Config
) -> None:
    command.downgrade(alembic_config, "base")
    try:
        assert _current_revision(migrated_engine) is None
        assert not EXPECTED_SCHEMAS & _schemas(migrated_engine)
    finally:
        command.upgrade(alembic_config, "head")

    assert _schemas(migrated_engine) >= EXPECTED_SCHEMAS


def test_session_scope_rolls_back_on_postgres(migrated_engine: Engine) -> None:
    with migrated_engine.begin() as conn:
        conn.execute(text("CREATE TABLE IF NOT EXISTS public.scope_probe (x int)"))
        conn.execute(text("TRUNCATE public.scope_probe"))
    try:
        with pytest.raises(RuntimeError), session_scope(migrated_engine) as session:
            session.execute(text("INSERT INTO public.scope_probe VALUES (1)"))
            raise RuntimeError("abort")
        with session_scope(migrated_engine) as session:
            session.execute(text("INSERT INTO public.scope_probe VALUES (2)"))

        with migrated_engine.connect() as conn:
            rows = list(conn.execute(text("SELECT x FROM public.scope_probe")).scalars())
        assert rows == [2]
    finally:
        with migrated_engine.begin() as conn:
            conn.execute(text("DROP TABLE IF EXISTS public.scope_probe"))
