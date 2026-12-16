from pathlib import Path
from typing import Any

import pytest
import yaml

from knowledge_assistant.identity.seed_files import (
    AccessItemRecord,
    IdentitySeed,
    SeedError,
    TeamRecord,
    UserRecord,
    load_identity_seed,
    validate_identity_seed,
)
from knowledge_assistant.sample_data.contracts import (
    AccessItemSeed,
    SeedData,
    TeamSeed,
    UserSeed,
)
from knowledge_assistant.sample_data.vocab import AccessItemKind

TEAMS: list[dict[str, Any]] = [
    {"id": "grid-ops", "name": "Grid Ops"},
    {"id": "legal-procurement", "name": "Legal & Procurement"},
]
USERS: list[dict[str, Any]] = [
    {
        "username": "dana.kim",
        "display_name": "Dana Kim",
        "email": "dana.kim@avathon.example",
        "team": "grid-ops",
        "aliases": ["Dana", "DK"],
    },
    {
        "username": "lee.contractor",
        "display_name": "Lee Contractor",
        "email": "lee@avathon.example",
        "team": "grid-ops",
        "restricted": True,
    },
]
ACCESS_ITEMS: list[dict[str, Any]] = [
    {"id": "teams:grid-ops", "kind": "teams_channel", "name": "Grid Ops", "team": "grid-ops"},
    {"id": "sp:legal", "kind": "sharepoint_folder", "name": "Legal", "team": "legal-procurement"},
]
USER_ACCESS: dict[str, list[str]] = {
    "dana.kim": ["teams:grid-ops", "sp:legal"],
    "lee.contractor": ["teams:grid-ops"],
}


def _write(root: Path, files: dict[str, Any]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for stem, data in files.items():
        (root / f"{stem}.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    return root


def _bare(root: Path) -> Path:
    return _write(
        root,
        {
            "teams": TEAMS,
            "users": USERS,
            "access_items": ACCESS_ITEMS,
            "user_access": USER_ACCESS,
        },
    )


def test_loads_bare_lists_and_mapping(tmp_path: Path) -> None:
    seed = load_identity_seed(_bare(tmp_path))

    assert [t.id for t in seed.teams] == ["grid-ops", "legal-procurement"]
    assert seed.users[0].aliases == ["Dana", "DK"]
    assert seed.users[1].aliases == []
    assert seed.access_items[1].kind == "sharepoint_folder"
    assert seed.user_access == USER_ACCESS


def test_loads_files_wrapped_in_their_stem_key(tmp_path: Path) -> None:
    root = _write(
        tmp_path,
        {
            "teams": {"teams": TEAMS},
            "users": {"users": USERS},
            "access_items": {"access_items": ACCESS_ITEMS},
            "user_access": {"user_access": USER_ACCESS},
        },
    )

    assert load_identity_seed(root).user_access == USER_ACCESS


def test_loads_user_access_as_a_list_of_entries(tmp_path: Path) -> None:
    _bare(tmp_path)
    _write(
        tmp_path,
        {
            "user_access": [
                {"username": user, "access_item_ids": items} for user, items in USER_ACCESS.items()
            ]
        },
    )

    assert load_identity_seed(tmp_path).user_access == USER_ACCESS


def test_ignores_files_identity_does_not_need(tmp_path: Path) -> None:
    _bare(tmp_path)
    _write(tmp_path, {"entities": [{"id": "org:voltix"}], "external_contacts": []})

    assert len(load_identity_seed(tmp_path).users) == 2


def test_missing_file_is_a_seed_error(tmp_path: Path) -> None:
    _bare(tmp_path)
    (tmp_path / "users.yaml").unlink()

    with pytest.raises(SeedError, match="missing seed file"):
        load_identity_seed(tmp_path)


def test_unknown_access_item_kind_is_rejected(tmp_path: Path) -> None:
    _bare(tmp_path)
    _write(tmp_path, {"access_items": [{"id": "x", "kind": "fax_machine", "name": "X"}]})

    with pytest.raises(SeedError, match="fax_machine"):
        load_identity_seed(tmp_path)


def test_dangling_references_are_reported_together(tmp_path: Path) -> None:
    _bare(tmp_path)
    _write(tmp_path, {"user_access": {"ghost": ["teams:grid-ops"], "dana.kim": ["nope"]}})

    with pytest.raises(SeedError) as excinfo:
        load_identity_seed(tmp_path)

    message = str(excinfo.value)
    assert "unknown user ghost" in message
    assert "unknown access item nope" in message


def test_validation_finds_duplicates_and_unknown_teams() -> None:
    seed = IdentitySeed(
        teams=[TeamRecord(id="a", name="A")],
        users=[
            UserRecord(username="x", display_name="X", email="x@e", team="a"),
            UserRecord(username="X", display_name="X2", email="X@E", team="b"),
        ],
        access_items=[AccessItemRecord(id="i", kind="meeting", name="I", team="zzz")],
    )

    errors = validate_identity_seed(seed)

    assert "duplicate username: x" in errors
    assert "duplicate email: x@e" in errors
    assert "user X: unknown team b" in errors
    assert "access item i: unknown team zzz" in errors


def test_reads_files_written_from_the_sample_data_contract(tmp_path: Path) -> None:
    """identity's private records stay compatible with sample_data's SeedData models."""
    contract = SeedData(
        teams=[TeamSeed(id="grid-ops", name="Grid Ops")],
        users=[
            UserSeed(
                username="dana.kim",
                display_name="Dana Kim",
                email="dana.kim@avathon.example",
                team="grid-ops",
                aliases=["Dana"],
                restricted=True,
            )
        ],
        external_contacts=[],
        entities=[],
        access_items=[
            AccessItemSeed(
                id="gh:grid-firmware",
                kind=AccessItemKind.GITHUB_REPO,
                name="grid-firmware",
                team="grid-ops",
            )
        ],
        user_access={"dana.kim": ["gh:grid-firmware"]},
    )
    dumped = contract.model_dump(mode="json")
    _write(tmp_path, {stem: dumped[stem] for stem in dumped})

    seed = load_identity_seed(tmp_path)

    assert seed.users[0].username == "dana.kim"
    assert seed.access_items[0].kind == AccessItemKind.GITHUB_REPO.value
    assert seed.user_access == contract.user_access
