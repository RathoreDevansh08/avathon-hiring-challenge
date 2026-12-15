"""File loaders for the committed corpus, seed registries and ground-truth files.

Layout (all relative to the data root, normally `data/`):

- `raw/<category>/<source>/<file>` + `<file>.meta.json` sidecar
- `seed/{teams,users,external_contacts,entities,access_items,user_access}.yaml`
- `planted_facts.yaml`, `planted_links.yaml`, `ground_truth/extractions.yaml`
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml
from pydantic import TypeAdapter

from knowledge_assistant.sample_data.contracts import (
    SOURCE_META,
    AccessItemSeed,
    EntitySeed,
    ExternalContactSeed,
    ExtractionTruth,
    PlantedFact,
    PlantedLink,
    SeedData,
    SourceMeta,
    TeamSeed,
    UserSeed,
)

META_SUFFIX = ".meta.json"
SEED_DIR = "seed"
RAW_DIR = "raw"
PLANTED_FACTS_FILE = "planted_facts.yaml"
PLANTED_LINKS_FILE = "planted_links.yaml"
EXTRACTIONS_FILE = Path("ground_truth") / "extractions.yaml"


class SampleDataError(Exception):
    """A sample-data file is missing or malformed."""


def read_yaml(path: Path) -> Any:
    """Parse a YAML file; a missing file is a `SampleDataError`."""
    if not path.is_file():
        raise SampleDataError(f"missing file: {path}")
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _yaml_list(path: Path, key: str) -> list[Any]:
    """Read a YAML file holding either a top-level list or `{<key>: [...]}`."""
    raw = read_yaml(path)
    if isinstance(raw, dict):
        raw = raw.get(key, [])
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise SampleDataError(f"{path}: expected a list under '{key}'")
    return raw


def content_path_for(meta_path: Path) -> Path:
    """`foo.pdf.meta.json` -> `foo.pdf`."""
    return meta_path.with_name(meta_path.name[: -len(META_SUFFIX)])


def iter_meta_files(raw_root: Path) -> Iterator[Path]:
    """Every sidecar under `raw_root`, in a stable order."""
    yield from sorted(raw_root.rglob(f"*{META_SUFFIX}"))


def parse_meta(meta_path: Path) -> SourceMeta:
    """Validate one sidecar against the `SourceMeta` contract (raises `ValidationError`)."""
    return SOURCE_META.validate_json(meta_path.read_bytes())


def load_seed(seed_root: Path) -> SeedData:
    access = read_yaml(seed_root / "user_access.yaml") or {}
    if isinstance(access, dict) and "user_access" in access:
        access = access["user_access"]
    return SeedData(
        teams=TypeAdapter(list[TeamSeed]).validate_python(
            _yaml_list(seed_root / "teams.yaml", "teams")
        ),
        users=TypeAdapter(list[UserSeed]).validate_python(
            _yaml_list(seed_root / "users.yaml", "users")
        ),
        external_contacts=TypeAdapter(list[ExternalContactSeed]).validate_python(
            _yaml_list(seed_root / "external_contacts.yaml", "external_contacts")
        ),
        entities=TypeAdapter(list[EntitySeed]).validate_python(
            _yaml_list(seed_root / "entities.yaml", "entities")
        ),
        access_items=TypeAdapter(list[AccessItemSeed]).validate_python(
            _yaml_list(seed_root / "access_items.yaml", "access_items")
        ),
        user_access=TypeAdapter(dict[str, list[str]]).validate_python(access),
    )


def load_planted_facts(data_root: Path) -> list[PlantedFact]:
    return TypeAdapter(list[PlantedFact]).validate_python(
        _yaml_list(data_root / PLANTED_FACTS_FILE, "facts")
    )


def load_planted_links(data_root: Path) -> list[PlantedLink]:
    return TypeAdapter(list[PlantedLink]).validate_python(
        _yaml_list(data_root / PLANTED_LINKS_FILE, "links")
    )


def load_extraction_truth(data_root: Path) -> list[ExtractionTruth]:
    return TypeAdapter(list[ExtractionTruth]).validate_python(
        _yaml_list(data_root / EXTRACTIONS_FILE, "documents")
    )
