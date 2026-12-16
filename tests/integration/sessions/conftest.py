"""Fixtures for sessions integration tests: a SessionService on the migrated test database.

`docs.documents` is owned by ingestion; tests seed it through SQLAlchemy reflection so they only
depend on the DATA-MODEL §6 columns sessions reads (doc_id, access_item_ids, owner_user_id,
session_id). Every other required column gets a type-appropriate placeholder.
"""

from collections.abc import Callable, Iterator
from datetime import UTC, date, datetime, timedelta
from itertools import count
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy import (
    ARRAY,
    JSON,
    Boolean,
    Date,
    DateTime,
    Engine,
    Enum,
    Float,
    Integer,
    MetaData,
    Numeric,
    String,
    Table,
    Uuid,
    delete,
    text,
)

from knowledge_assistant.identity import AccessContext
from knowledge_assistant.sample_data import SourceMeta
from knowledge_assistant.sessions.service import SessionService

_PLAUSIBLE_TEXT = {
    "sub_type": "contract",
    "category": "enterprise",
    "format": "pdf",
    "sensitivity": "internal",
    "container_kind": "sharepoint_folder",
    "source_system": "sharepoint",
    "language": "en",
}


class SteppingClock:
    """Deterministic clock: each call is one second after the previous one."""

    def __init__(self, start: datetime) -> None:
        self._ticks = count()
        self._start = start

    def __call__(self) -> datetime:
        return self._start + timedelta(seconds=next(self._ticks))


class FakeIngest:
    """Stands in for ingestion.ingest_upload: records calls and writes a docs row like it would."""

    def __init__(self, seed_doc: Callable[..., None]) -> None:
        self.calls: list[tuple[Path, SourceMeta, UUID, UUID]] = []
        self._seed_doc = seed_doc

    def __call__(
        self, path: Path, meta: SourceMeta, *, owner_user_id: UUID, session_id: UUID
    ) -> str:
        self.calls.append((path, meta, owner_user_id, session_id))
        self._seed_doc(
            meta.doc_id,
            access_item_ids=list(meta.access_item_ids),
            owner_user_id=owner_user_id,
            session_id=session_id,
        )
        return meta.doc_id


def make_ctx(username: str, access_item_ids: set[str]) -> AccessContext:
    return AccessContext(
        user_id=uuid4(),
        username=username,
        person_id=f"person:{username}",
        display_name=username.replace(".", " ").title(),
        team_ids=frozenset({"ops"}),
        access_item_ids=frozenset(access_item_ids),
    )


def _placeholder(column_name: str, column_type: Any) -> object:
    if isinstance(column_type, Enum):
        preferred = _PLAUSIBLE_TEXT.get(column_name)
        return preferred if preferred in column_type.enums else column_type.enums[0]
    if isinstance(column_type, ARRAY):
        return []
    if isinstance(column_type, JSON):
        return {}
    if isinstance(column_type, DateTime):
        return datetime(2026, 1, 1, tzinfo=UTC)
    if isinstance(column_type, Date):
        return date(2026, 1, 1)
    if isinstance(column_type, Boolean):
        return True
    if isinstance(column_type, Integer | Numeric | Float):
        return 1
    if isinstance(column_type, Uuid):
        return uuid4()
    if isinstance(column_type, String):
        return _PLAUSIBLE_TEXT.get(column_name, f"test-{column_name}")
    return None


@pytest.fixture
def seed_doc(migrated_engine: Engine) -> Iterator[Callable[..., None]]:
    """Insert a `docs.documents` row; every row seeded here is deleted afterwards."""
    documents = Table("documents", MetaData(), schema="docs", autoload_with=migrated_engine)
    seeded: list[str] = []

    def _seed(
        doc_id: str,
        *,
        access_item_ids: list[str],
        owner_user_id: UUID | None = None,
        session_id: UUID | None = None,
    ) -> None:
        values: dict[str, object] = {}
        for column in documents.columns:
            if not column.nullable and column.server_default is None:
                values[column.name] = _placeholder(column.name, column.type)
        values.update(doc_id=doc_id, access_item_ids=access_item_ids)
        if "owner_user_id" in documents.columns:
            values["owner_user_id"] = owner_user_id
        if "session_id" in documents.columns:
            values["session_id"] = session_id
        with migrated_engine.begin() as conn:
            conn.execute(documents.insert().values(**values))
        seeded.append(doc_id)

    yield _seed

    if seeded:
        with migrated_engine.begin() as conn:
            conn.execute(delete(documents).where(documents.c.doc_id.in_(seeded)))


@pytest.fixture
def ctx_factory() -> Callable[[str, set[str]], AccessContext]:
    return make_ctx


@pytest.fixture
def clean_sessions(migrated_engine: Engine) -> Iterator[None]:
    def _truncate() -> None:
        with migrated_engine.begin() as conn:
            conn.execute(text("TRUNCATE sessions.search_sessions CASCADE"))
            conn.execute(text("SELECT sessions.refresh_popular_searches()"))

    _truncate()
    yield
    _truncate()


@pytest.fixture
def fake_ingest(seed_doc: Callable[..., None]) -> FakeIngest:
    return FakeIngest(seed_doc)


@pytest.fixture
def service(
    migrated_engine: Engine, clean_sessions: None, fake_ingest: FakeIngest
) -> SessionService:
    # Start "now - 1 h" so every write stays inside the 30-day popular-searches window.
    clock = SteppingClock(datetime.now(UTC) - timedelta(hours=1))
    return SessionService(migrated_engine, clock=clock, ingest=fake_ingest)
