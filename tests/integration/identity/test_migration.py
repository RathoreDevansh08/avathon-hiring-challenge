"""Schema created by migration 0002 (identity)."""

import pytest
from sqlalchemy import Engine, text

from knowledge_assistant.sample_data.vocab import AccessItemKind

pytestmark = pytest.mark.integration

EXPECTED_TABLES = {
    "teams",
    "users",
    "access_items",
    "user_access_items",
    "auth_sessions",
    "login_events",
}


def test_identity_tables_exist(migrated_engine: Engine) -> None:
    with migrated_engine.connect() as conn:
        tables = set(
            conn.execute(
                text(
                    "SELECT table_name FROM information_schema.tables "
                    "WHERE table_schema = 'identity'"
                )
            ).scalars()
        )

    assert tables >= EXPECTED_TABLES


def test_access_item_kind_enum_matches_vocabulary(migrated_engine: Engine) -> None:
    with migrated_engine.connect() as conn:
        labels = set(
            conn.execute(
                text(
                    "SELECT e.enumlabel FROM pg_enum e "
                    "JOIN pg_type t ON t.oid = e.enumtypid "
                    "JOIN pg_namespace n ON n.oid = t.typnamespace "
                    "WHERE n.nspname = 'identity' AND t.typname = 'access_item_kind'"
                )
            ).scalars()
        )

    assert labels == {kind.value for kind in AccessItemKind}


def test_username_and_email_are_citext(migrated_engine: Engine) -> None:
    with migrated_engine.connect() as conn:
        types = dict(
            conn.execute(
                text(
                    "SELECT column_name, udt_name FROM information_schema.columns "
                    "WHERE table_schema = 'identity' AND table_name = 'users' "
                    "AND column_name IN ('username', 'email')"
                )
            ).tuples()
        )

    assert types == {"username": "citext", "email": "citext"}
