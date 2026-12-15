import pytest
from sqlalchemy import Engine, create_engine, text

from knowledge_assistant.platform import create_db_engine, get_engine, session_scope


@pytest.fixture
def sqlite_engine() -> Engine:
    engine = create_engine("sqlite://")
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE probe (x INTEGER)"))
    return engine


def _count(engine: Engine) -> int:
    with engine.connect() as conn:
        return int(conn.execute(text("SELECT count(*) FROM probe")).scalar_one())


def test_session_scope_commits_on_success(sqlite_engine: Engine) -> None:
    with session_scope(sqlite_engine) as session:
        session.execute(text("INSERT INTO probe VALUES (1)"))

    assert _count(sqlite_engine) == 1


def test_session_scope_rolls_back_and_reraises_on_error(sqlite_engine: Engine) -> None:
    with pytest.raises(RuntimeError, match="boom"), session_scope(sqlite_engine) as session:
        session.execute(text("INSERT INTO probe VALUES (1)"))
        raise RuntimeError("boom")

    assert _count(sqlite_engine) == 0


def test_create_db_engine_targets_the_given_url_without_connecting() -> None:
    engine = create_db_engine("postgresql+psycopg://u:p@localhost:5433/example")

    assert engine.url.database == "example"
    assert engine.url.port == 5433
    assert engine.dialect.driver == "psycopg"


def test_get_engine_uses_settings_and_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEO4J_PASSWORD", "test-neo4j-password")
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@db.internal:6543/from_settings")
    from knowledge_assistant.platform import get_settings

    get_settings.cache_clear()
    get_engine.cache_clear()
    try:
        engine = get_engine()

        assert engine.url.host == "db.internal"
        assert engine.url.database == "from_settings"
        assert get_engine() is engine
    finally:
        get_engine.cache_clear()
        get_settings.cache_clear()
