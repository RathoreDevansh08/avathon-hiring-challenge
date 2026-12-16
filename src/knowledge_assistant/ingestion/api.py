"""Public API of the ingestion module (spec/SPEC-ingestion.md).

Owns Postgres schema `docs` (spec/DATA-MODEL.md §6) and the Neo4j projection (§7). The table and
graph layouts in DATA-MODEL are part of this contract: `retrieval` queries them directly.

The functions here wire the process-wide platform clients into `service.IngestionService`; code
that needs other clients (tests, scripts) builds the service itself with injected dependencies.
"""

import os
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID

from pydantic import BaseModel, Field

from knowledge_assistant.platform import (
    get_embedder,
    get_engine,
    get_llm,
    get_neo4j_driver,
    get_settings,
)
from knowledge_assistant.sample_data import EntityType, SeedData, SourceMeta, load_seed
from knowledge_assistant.telemetry import instrument

if TYPE_CHECKING:
    from knowledge_assistant.ingestion.service import IngestionService

SEED_DIRNAME = "seed"
MAX_PARSE_WORKERS = 4


class DocFailure(BaseModel):
    doc_id: str | None
    path: str
    reason: str


class IngestionReport(BaseModel):
    processed: int = 0
    skipped_unchanged: int = 0
    failed: list[DocFailure] = Field(default_factory=list)
    pruned: int = 0
    by_sub_type: dict[str, int] = Field(default_factory=dict)
    # % of docs with each role/date/attribute filled, per sub_type
    field_coverage: dict[str, dict[str, float]] = Field(default_factory=dict)
    provisional_entities: list[str] = Field(default_factory=list)
    dropped_extractions: int = 0  # failed the evidence-span check
    links_by_type: dict[str, int] = Field(default_factory=dict)
    duration_s: float = 0.0
    extraction_duration_s: float = 0.0

    @property
    def ok(self) -> bool:
        return not self.failed


class GraphSyncReport(BaseModel):
    nodes_by_label: dict[str, int] = Field(default_factory=dict)
    edges_by_type: dict[str, int] = Field(default_factory=dict)
    drift: list[str] = Field(default_factory=list)  # empty = projection matches Postgres

    @property
    def ok(self) -> bool:
        return not self.drift


class PersonRecord(BaseModel):
    person_id: str  # "person:<username>" or "ext:<email>"
    display_name: str
    email: str | None = None
    aliases: list[str] = Field(default_factory=list)
    is_external: bool = False
    team_id: str | None = None
    org_id: str | None = None


class EntityRecord(BaseModel):
    entity_id: str
    type: EntityType
    name: str
    aliases: list[str] = Field(default_factory=list)
    provisional: bool = False


class RegistryMatch(BaseModel):
    """A canonical thing a free-text name may refer to."""

    id: str  # person / entity / topic / container / doc id
    kind: str  # "person" | "entity" | "topic" | "container" | "document"
    type: str | None = None  # EntityType for entities, ContainerKind for containers
    label: str
    score: float  # 0..1


def default_service(
    *, seed: SeedData | None = None, with_llm: bool = True, parse_workers: int = 0
) -> "IngestionService":
    """An `IngestionService` on the process-wide platform clients.

    The LLM is wrapped with `telemetry.instrument` so every extraction call is recorded. It is
    only created when needed (`with_llm`), so read-only lookups work without LLM configuration.
    """
    from knowledge_assistant.ingestion.service import IngestionService

    llm = instrument(get_llm(), module="ingestion") if with_llm else None
    return IngestionService(
        engine=get_engine(),
        driver=get_neo4j_driver(),
        llm=llm,
        embedder=get_embedder(),
        seed=seed,
        parse_workers=parse_workers,
        llm_concurrency=get_settings().llm_max_concurrency,
    )


def _seed_for(source_dir: Path) -> SeedData | None:
    """`data/raw` -> `data/seed` (the committed layout); None when there is no seed dir."""
    seed_dir = source_dir.resolve().parent / SEED_DIRNAME
    return load_seed(seed_dir) if seed_dir.is_dir() else None


def run_ingestion(source_dir: Path, *, force: bool = False, prune: bool = False) -> IngestionReport:
    workers = min(MAX_PARSE_WORKERS, os.cpu_count() or 1)
    service = default_service(seed=_seed_for(source_dir), parse_workers=workers)
    return service.run(source_dir, force=force, prune=prune)


def ingest_upload(path: Path, meta: SourceMeta, *, owner_user_id: UUID, session_id: UUID) -> str:
    """Ingest one file into a session (visible only to its owner there). Returns the doc id."""
    return default_service().ingest_upload(
        path, meta, owner_user_id=owner_user_id, session_id=session_id
    )


def graph_sync(*, verify: bool = False) -> GraphSyncReport:
    return default_service(with_llm=False).graph_sync(verify=verify)


def get_person(person_id: str) -> PersonRecord | None:
    return default_service(with_llm=False).get_person(person_id)


def get_entity(entity_id: str) -> EntityRecord | None:
    return default_service(with_llm=False).get_entity(entity_id)


def search_registry(name: str, *, kind: str | None = None, limit: int = 5) -> list[RegistryMatch]:
    """Exact id/email/alias first, then Neo4j full-text, then embedding similarity."""
    return default_service(with_llm=False).search_registry(name, kind=kind, limit=limit)
