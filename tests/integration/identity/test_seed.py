"""Seeding from YAML: upsert semantics, exact grants, directory, and the committed data/seed."""

from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
import yaml

from knowledge_assistant.identity import IdentityService, UserNotFound
from knowledge_assistant.identity.seed_files import load_identity_seed
from knowledge_assistant.sample_data import load_seed

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[3]
DEMO_PHRASE = "seed-demo-login-phrase"


def _write_seed(root: Path, suffix: str, user_access: dict[str, list[str]]) -> Path:
    team = f"team-{suffix}"
    files: dict[str, Any] = {
        "teams": [{"id": team, "name": f"Team {suffix}"}],
        "users": [
            {
                "username": f"alice.{suffix}",
                "display_name": "Alice Example",
                "email": f"alice.{suffix}@avathon.example",
                "team": team,
                "aliases": ["Alice", "AE"],
            },
            {
                "username": f"bob.{suffix}",
                "display_name": "Bob Example",
                "email": f"bob.{suffix}@avathon.example",
                "team": team,
            },
        ],
        "access_items": [
            {"id": f"mail:{suffix}", "kind": "email_group", "name": "Mail", "team": team},
            {"id": f"repo:{suffix}", "kind": "github_repo", "name": "Repo"},
        ],
        "user_access": user_access,
    }
    root.mkdir(parents=True, exist_ok=True)
    for stem, data in files.items():
        (root / f"{stem}.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    return root


def _contexts(service: IdentityService) -> dict[str, frozenset[str]]:
    """Access items per active user; other tests in the shared DB deactivate some users."""
    contexts: dict[str, frozenset[str]] = {}
    for user in service.list_users():
        try:
            contexts[user.username] = service.get_access_context(user.user_id).access_item_ids
        except UserNotFound:
            continue
    return contexts


def test_seed_grants_match_user_access_exactly(service: IdentityService, tmp_path: Path) -> None:
    s = uuid4().hex[:8]
    root = _write_seed(tmp_path, s, {f"alice.{s}": [f"mail:{s}", f"repo:{s}"]})

    service.seed(load_identity_seed(root), password=DEMO_PHRASE)

    contexts = _contexts(service)
    assert contexts[f"alice.{s}"] == {f"mail:{s}", f"repo:{s}"}
    assert contexts[f"bob.{s}"] == frozenset()  # no entry -> no grants


def test_reseeding_updates_in_place(service: IdentityService, tmp_path: Path) -> None:
    s = uuid4().hex[:8]
    first = _write_seed(tmp_path / "1", s, {f"alice.{s}": [f"mail:{s}", f"repo:{s}"]})
    second = _write_seed(
        tmp_path / "2", s, {f"alice.{s}": [f"repo:{s}"], f"bob.{s}": [f"mail:{s}"]}
    )

    service.seed(load_identity_seed(first), password=DEMO_PHRASE)
    ids_before = {u.username: u.user_id for u in service.list_users()}
    service.seed(load_identity_seed(second), password=DEMO_PHRASE)

    contexts = _contexts(service)
    assert contexts[f"alice.{s}"] == {f"repo:{s}"}
    assert contexts[f"bob.{s}"] == {f"mail:{s}"}
    assert {u.username: u.user_id for u in service.list_users()}[f"alice.{s}"] == ids_before[
        f"alice.{s}"
    ]


def test_seeded_users_can_log_in_and_appear_in_the_directory(
    service: IdentityService, tmp_path: Path
) -> None:
    s = uuid4().hex[:8]
    service.seed(load_identity_seed(_write_seed(tmp_path, s, {})), password=DEMO_PHRASE)

    session = service.authenticate(f"alice.{s}", DEMO_PHRASE)
    directory = {u.username: u for u in service.list_users()}

    alice = directory[f"alice.{s}"]
    assert alice.user_id == session.user_id
    assert alice.display_name == "Alice Example"
    assert alice.aliases == ["Alice", "AE"]
    assert alice.team_id == f"team-{s}"
    assert not hasattr(alice, "password_hash")


def test_committed_seed_matches_user_access_yaml(service: IdentityService) -> None:
    """Success criterion: get_access_context for every seed user equals user_access.yaml."""
    seed_root = REPO_ROOT / "data" / "seed"
    expected = load_seed(seed_root)  # sample_data's own reader is the reference

    service.seed(load_identity_seed(seed_root), password=DEMO_PHRASE)

    contexts = _contexts(service)
    for user in expected.users:
        assert contexts[user.username] == frozenset(expected.user_access.get(user.username, []))
    restricted = [u.username for u in expected.users if u.restricted]
    assert restricted, "the demo seed needs at least one restricted user"
    everything = {item.id for item in expected.access_items}
    assert all(contexts[name] < everything for name in restricted)
