"""Fixtures for identity integration tests: fake clock, injected service, unique test users.

Every test creates its own uniquely named team/user/access items, so tests never truncate
shared tables and don't interfere with each other or with other modules' tests.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
from sqlalchemy import Engine, text

from knowledge_assistant.identity import IdentityService

SAMPLE_LOGIN_PHRASE = "integration-test-login-phrase"


class FakeClock:
    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, delta: timedelta) -> None:
        self.now += delta


@dataclass(frozen=True)
class SeededUser:
    user_id: UUID
    username: str
    password: str
    team_slug: str
    access_item_ids: frozenset[str]


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock(datetime(2026, 3, 1, 9, 0, tzinfo=UTC))


@pytest.fixture
def service(migrated_engine: Engine, clock: FakeClock) -> IdentityService:
    return IdentityService(migrated_engine, clock=clock)


@pytest.fixture
def make_user(service: IdentityService, migrated_engine: Engine) -> Callable[..., SeededUser]:
    def factory(*, n_items: int = 2) -> SeededUser:
        suffix = uuid4().hex[:10]
        username = f"user.{suffix}"
        team_slug = f"team-{suffix}"
        item_ids = [f"teams:{suffix}-{i}" for i in range(n_items)]
        with migrated_engine.begin() as conn:
            for item_id in item_ids:
                conn.execute(
                    text(
                        "INSERT INTO identity.access_items (id, kind, name) "
                        "VALUES (:id, 'teams_channel', :name)"
                    ),
                    {"id": item_id, "name": item_id},
                )
        user_id = service.create_user(
            username=username,
            display_name=f"User {suffix}",
            email=f"{username}@avathon.example",
            team_slug=team_slug,
            team_name=f"Team {suffix}",
            password=SAMPLE_LOGIN_PHRASE,
            aliases=[f"U{suffix[:3]}"],
            access_item_ids=item_ids,
        )
        return SeededUser(user_id, username, SAMPLE_LOGIN_PHRASE, team_slug, frozenset(item_ids))

    return factory
