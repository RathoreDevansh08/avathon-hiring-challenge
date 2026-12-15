"""Public API of the sample-data module (spec/SPEC-sample-data.md). CONTRACT: stubs."""

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from knowledge_assistant.sample_data.contracts import (
    ExtractionTruth,
    PlantedFact,
    PlantedLink,
    SeedData,
    SourceMeta,
)


@dataclass(frozen=True)
class CorpusDocument:
    path: Path  # the content file
    meta: SourceMeta


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    counts_by_sub_type: dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors


def iter_corpus(raw_root: Path) -> Iterator[CorpusDocument]:
    """Yield every content file under `data/raw/` with its validated sidecar metadata."""
    raise NotImplementedError("contract stub: implemented by the sample-data module")


def load_seed(seed_root: Path) -> SeedData:
    """Load `data/seed/*.yaml` (teams, users, external contacts, entities, access items)."""
    raise NotImplementedError("contract stub: implemented by the sample-data module")


def load_planted_facts(data_root: Path) -> list[PlantedFact]:
    raise NotImplementedError("contract stub: implemented by the sample-data module")


def load_planted_links(data_root: Path) -> list[PlantedLink]:
    raise NotImplementedError("contract stub: implemented by the sample-data module")


def load_extraction_truth(data_root: Path) -> list[ExtractionTruth]:
    raise NotImplementedError("contract stub: implemented by the sample-data module")


def validate(data_root: Path) -> ValidationReport:
    """All checks in SPEC-sample-data `validate`. CI runs it."""
    raise NotImplementedError("contract stub: implemented by the sample-data module")
