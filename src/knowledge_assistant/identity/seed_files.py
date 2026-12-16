"""Read the identity-relevant part of `data/seed/` (teams, users, access items, user_access).

identity and sample_data are independent siblings in the capability map (pyproject
import-linter layers), so identity can't call `sample_data.load_seed`. These private models
mirror the identity-relevant fields of `sample_data.contracts.{TeamSeed, UserSeed,
AccessItemSeed}` and ignore the rest; a unit test checks they stay compatible.

Each file holds either a bare list/mapping or a mapping keyed by the file stem, e.g.
`teams.yaml` may be `[...]` or `{teams: [...]}`.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from knowledge_assistant.identity.models import ACCESS_ITEM_KINDS


class SeedError(ValueError):
    """The seed files are missing, malformed or inconsistent."""


class _Lenient(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")


class TeamRecord(_Lenient):
    id: str
    name: str


class UserRecord(_Lenient):
    username: str
    display_name: str
    email: str
    team: str
    aliases: list[str] = Field(default_factory=list)


class AccessItemRecord(_Lenient):
    id: str
    kind: str
    name: str
    team: str | None = None

    @field_validator("kind")
    @classmethod
    def _known_kind(cls, kind: str) -> str:
        if kind not in ACCESS_ITEM_KINDS:
            raise ValueError(f"unknown access item kind {kind!r}")
        return kind


@dataclass(frozen=True)
class IdentitySeed:
    teams: list[TeamRecord]
    users: list[UserRecord]
    access_items: list[AccessItemRecord]
    user_access: dict[str, list[str]] = field(default_factory=dict)


def _read_yaml(path: Path) -> Any:
    if not path.is_file():
        raise SeedError(f"missing seed file: {path}")
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise SeedError(f"invalid YAML in {path}: {exc}") from exc


def _unwrap(data: Any, key: str) -> Any:
    if isinstance(data, dict) and set(data) == {key}:
        return data[key]
    return data


def _read_list(seed_root: Path, stem: str) -> list[Any]:
    data = _unwrap(_read_yaml(seed_root / f"{stem}.yaml"), stem)
    if data is None:
        return []
    if not isinstance(data, list):
        raise SeedError(f"{stem}.yaml must contain a list of records")
    return data


def _read_user_access(seed_root: Path) -> dict[str, list[str]]:
    data = _unwrap(_read_yaml(seed_root / "user_access.yaml"), "user_access")
    if data is None:
        return {}
    if isinstance(data, list):  # [{username: ..., access_item_ids: [...]}, ...]
        mapping: dict[str, list[str]] = {}
        for entry in data:
            if not isinstance(entry, dict):
                raise SeedError("user_access.yaml list entries must be mappings")
            username = entry.get("username", entry.get("user"))
            items = entry.get("access_item_ids", entry.get("access_items", []))
            mapping[str(username)] = [str(item) for item in items or []]
        return mapping
    if not isinstance(data, dict):
        raise SeedError("user_access.yaml must map usernames to access item ids")
    return {str(user): [str(item) for item in items or []] for user, items in data.items()}


def load_identity_seed(seed_root: Path) -> IdentitySeed:
    try:
        seed = IdentitySeed(
            teams=[TeamRecord.model_validate(t) for t in _read_list(seed_root, "teams")],
            users=[UserRecord.model_validate(u) for u in _read_list(seed_root, "users")],
            access_items=[
                AccessItemRecord.model_validate(a) for a in _read_list(seed_root, "access_items")
            ],
            user_access=_read_user_access(seed_root),
        )
    except ValueError as exc:  # pydantic.ValidationError is a ValueError
        if isinstance(exc, SeedError):
            raise
        raise SeedError(f"invalid seed record: {exc}") from exc
    errors = validate_identity_seed(seed)
    if errors:
        raise SeedError("inconsistent seed data:\n- " + "\n- ".join(errors))
    return seed


def validate_identity_seed(seed: IdentitySeed) -> list[str]:
    """Referential and uniqueness checks. Pure; returns human-readable errors."""
    errors: list[str] = []
    team_ids = [t.id for t in seed.teams]
    usernames = [u.username.casefold() for u in seed.users]
    emails = [u.email.casefold() for u in seed.users]
    item_ids = [a.id for a in seed.access_items]

    for label, values in (
        ("team id", team_ids),
        ("username", usernames),
        ("email", emails),
        ("access item id", item_ids),
    ):
        duplicates = sorted({v for v in values if values.count(v) > 1})
        errors.extend(f"duplicate {label}: {value}" for value in duplicates)

    known_teams, known_items = set(team_ids), set(item_ids)
    known_users = set(usernames)
    for user in seed.users:
        if user.team not in known_teams:
            errors.append(f"user {user.username}: unknown team {user.team}")
    for item in seed.access_items:
        if item.team is not None and item.team not in known_teams:
            errors.append(f"access item {item.id}: unknown team {item.team}")
    for username, items in sorted(seed.user_access.items()):
        if username.casefold() not in known_users:
            errors.append(f"user_access: unknown user {username}")
        errors.extend(
            f"user_access[{username}]: unknown access item {item}"
            for item in items
            if item not in known_items
        )
    return errors
