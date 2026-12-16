"""Public API of the sample-data module (spec/SPEC-sample-data.md)."""

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from knowledge_assistant.sample_data import loaders
from knowledge_assistant.sample_data.contracts import (
    ExtractionTruth,
    PlantedFact,
    PlantedLink,
    SeedData,
    SourceMeta,
)
from knowledge_assistant.sample_data.validator import run_checks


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
    """Yield every content file under `data/raw/` with its validated sidecar metadata.

    Raises `pydantic.ValidationError` for an invalid sidecar and `SampleDataError` when the
    content file next to a sidecar is missing. Use `validate` to collect every problem instead.
    """
    for meta_path in loaders.iter_meta_files(raw_root):
        content = loaders.content_path_for(meta_path)
        if not content.is_file():
            raise loaders.SampleDataError(f"sidecar without content file: {meta_path}")
        yield CorpusDocument(path=content, meta=loaders.parse_meta(meta_path))


def load_seed(seed_root: Path) -> SeedData:
    """Load `data/seed/*.yaml` (teams, users, external contacts, entities, access items)."""
    return loaders.load_seed(seed_root)


def load_planted_facts(data_root: Path) -> list[PlantedFact]:
    return loaders.load_planted_facts(data_root)


def load_planted_links(data_root: Path) -> list[PlantedLink]:
    return loaders.load_planted_links(data_root)


def load_extraction_truth(data_root: Path) -> list[ExtractionTruth]:
    return loaders.load_extraction_truth(data_root)


def validate(data_root: Path) -> ValidationReport:
    """All checks in SPEC-sample-data `validate`. CI runs it.

    Golden-set doc ids are also checked when `<data_root>/../eval/` exists.
    """
    eval_root = data_root.resolve().parent / "eval"
    errors, counts = run_checks(data_root, eval_root=eval_root if eval_root.is_dir() else None)
    return ValidationReport(errors=errors, counts_by_sub_type=counts)
