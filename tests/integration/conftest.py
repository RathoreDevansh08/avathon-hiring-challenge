"""Shared fixtures for integration tests: a dedicated `<db>_test` database, migrated to head.

Requires `docker compose up -d postgres neo4j`. Tests never touch the dev database itself.
"""

from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import URL, make_url

from knowledge_assistant.platform import create_db_engine, get_settings

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def test_database_url() -> URL:
    dev_url = make_url(get_settings().database_url.get_secret_value())
    test_url = dev_url.set(database=f"{dev_url.database}_test")

    admin = create_engine(dev_url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :name"),
                {"name": test_url.database},
            ).scalar()
            if not exists:
                conn.execute(text(f'CREATE DATABASE "{test_url.database}"'))
    finally:
        admin.dispose()
    return test_url


@pytest.fixture(scope="session")
def alembic_config(test_database_url: URL) -> Config:
    config = Config(str(REPO_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(REPO_ROOT / "migrations"))
    # configparser treats '%' as interpolation, so escape it in the URL.
    url = test_database_url.render_as_string(hide_password=False).replace("%", "%%")
    config.set_main_option("sqlalchemy.url", url)
    return config


@pytest.fixture(scope="session")
def migrated_engine(alembic_config: Config, test_database_url: URL) -> Iterator[Engine]:
    command.upgrade(alembic_config, "head")
    engine = create_db_engine(test_database_url.render_as_string(hide_password=False))
    yield engine
    engine.dispose()
