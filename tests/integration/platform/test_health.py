from collections.abc import Iterator

import pytest
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import URL

from knowledge_assistant.platform import create_db_engine
from knowledge_assistant.platform.health import default_checks, exit_code, run_checks

pytestmark = pytest.mark.integration


@pytest.fixture
def unmigrated_engine(test_database_url: URL) -> Iterator[Engine]:
    """A fresh database with no migrations applied, dropped afterwards."""
    empty_url = test_database_url.set(database=f"{test_database_url.database}_empty")
    admin = create_engine(test_database_url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text(f'DROP DATABASE IF EXISTS "{empty_url.database}"'))
        conn.execute(text(f'CREATE DATABASE "{empty_url.database}"'))
    engine = create_db_engine(empty_url.render_as_string(hide_password=False))
    try:
        yield engine
    finally:
        engine.dispose()
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{empty_url.database}"'))
        admin.dispose()


def test_all_infrastructure_checks_pass_against_the_running_stack(
    migrated_engine: Engine,
) -> None:
    # The LLM row depends on which provider .env selects; providers are covered by the
    # contract suite (test_llm_contract.py) against each real service instead.
    results = run_checks(default_checks(engine=migrated_engine, include_llm=False))

    failures = [r for r in results if not r.ok]
    assert failures == []
    assert exit_code(results) == 0


def test_unmigrated_database_fails_pgvector_and_schema_checks_with_a_hint(
    unmigrated_engine: Engine,
) -> None:
    results = {r.name: r for r in run_checks(default_checks(engine=unmigrated_engine))}

    assert results["postgres"].ok
    assert not results["pgvector"].ok
    assert not results["schemas"].ok
    assert "alembic upgrade head" in results["pgvector"].detail
    assert "alembic upgrade head" in results["schemas"].detail
    assert exit_code(list(results.values())) == 1
