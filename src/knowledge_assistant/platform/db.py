"""Postgres engine factory and transactional session scope."""

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session

from knowledge_assistant.platform.settings import get_settings

POOL_SIZE = 5
MAX_OVERFLOW = 10
POOL_RECYCLE_S = 1800


def create_db_engine(url: str) -> Engine:
    """Build a pooled engine. No connection is opened until first use."""
    return create_engine(
        url,
        pool_size=POOL_SIZE,
        max_overflow=MAX_OVERFLOW,
        pool_recycle=POOL_RECYCLE_S,
        pool_pre_ping=True,
    )


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Process-wide engine for `DATABASE_URL`."""
    return create_db_engine(get_settings().database_url.get_secret_value())


@contextmanager
def session_scope(engine: Engine | None = None) -> Iterator[Session]:
    """Commit on success, roll back and re-raise on any exception, always close."""
    with Session(engine or get_engine(), expire_on_commit=False) as session:
        try:
            yield session
            session.commit()
        except BaseException:
            session.rollback()
            raise
