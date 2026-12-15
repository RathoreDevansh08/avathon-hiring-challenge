"""Public API of the ingestion module (spec/SPEC-ingestion.md). CONTRACT: stubs until implemented.

Owns Postgres schema `docs` (spec/DATA-MODEL.md §6) and the Neo4j projection (§7). The table and
graph layouts in DATA-MODEL are part of this contract: `retrieval` queries them directly.
"""

from pathlib import Path
from uuid import UUID

from pydantic import BaseModel, Field

from knowledge_assistant.sample_data import EntityType, SourceMeta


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


def run_ingestion(source_dir: Path, *, force: bool = False, prune: bool = False) -> IngestionReport:
    raise NotImplementedError("contract stub: implemented by the ingestion module")


def ingest_upload(path: Path, meta: SourceMeta, *, owner_user_id: UUID, session_id: UUID) -> str:
    """Ingest one file into a session (visible only to its owner there). Returns the doc id."""
    raise NotImplementedError("contract stub: implemented by the ingestion module")


def graph_sync(*, verify: bool = False) -> GraphSyncReport:
    raise NotImplementedError("contract stub: implemented by the ingestion module")


def get_person(person_id: str) -> PersonRecord | None:
    raise NotImplementedError("contract stub: implemented by the ingestion module")


def get_entity(entity_id: str) -> EntityRecord | None:
    raise NotImplementedError("contract stub: implemented by the ingestion module")


def search_registry(name: str, *, kind: str | None = None, limit: int = 5) -> list[RegistryMatch]:
    """Exact id/email/alias first, then Neo4j full-text, then embedding similarity."""
    raise NotImplementedError("contract stub: implemented by the ingestion module")
