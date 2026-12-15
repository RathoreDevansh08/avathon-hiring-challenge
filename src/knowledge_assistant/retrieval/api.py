"""Public API of the retrieval module (spec/SPEC-retrieval.md). CONTRACT: stubs until implemented.

Every function takes the caller's AccessContext and applies the ACL inside SQL/Cypher.
"""

from datetime import date, datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from knowledge_assistant.identity import AccessContext
from knowledge_assistant.ingestion import (
    Category,
    DateKind,
    Format,
    LinkType,
    Role,
    Sensitivity,
    SubType,
)

SearchMode = Literal["semantic", "fts", "hybrid"]
Scope = Literal["global", "team", "personal"]
TemplateId = Literal[
    "related_docs",
    "docs_by_entity",
    "docs_by_person",
    "people_for",
    "decisions",
    "action_items",
    "thread_or_series",
    "timeline",
    "version_chain",
]
# Allow-listed attribute filter keys (DATA-MODEL §2). Values are matched with jsonb containment.
AttrKey = Literal[
    "contract.status",
    "contract.contract_type",
    "contract.counterparty",
    "sop.status",
    "sop.process_area",
    "report.report_type",
    "design_doc.status",
    "github.state",
    "github.labels",
    "github.repo",
    "confluence.space",
    "confluence.labels",
]


# --- request -------------------------------------------------------------------------------


class PersonFilter(BaseModel):
    person_id: str
    roles: list[Role] = Field(default_factory=list)  # [] = any role


class DateFilter(BaseModel):
    kind: DateKind = DateKind.EVENT
    from_: date | None = Field(default=None, alias="from")
    to: date | None = None

    model_config = {"populate_by_name": True}


class RelatedFilter(BaseModel):
    doc_id: str
    link_types: list[LinkType] = Field(default_factory=list)  # [] = any
    hops: int = Field(default=1, ge=1, le=3)


class SearchFilters(BaseModel):
    people: list[PersonFilter] = Field(default_factory=list)
    dates: list[DateFilter] = Field(default_factory=list)
    scope: Scope = "global"
    formats: list[Format] = Field(default_factory=list)
    categories: list[Category] = Field(default_factory=list)
    sub_types: list[SubType] = Field(default_factory=list)
    source_systems: list[str] = Field(default_factory=list)
    containers: list[str] = Field(default_factory=list)
    teams: list[str] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    speakers: list[str] = Field(default_factory=list)
    attributes: dict[AttrKey, str | list[str]] = Field(default_factory=dict)
    sensitivity: list[Sensitivity] = Field(default_factory=list)
    latest_only: bool = False
    related: RelatedFilter | None = None
    doc_ids: list[str] = Field(default_factory=list)
    session_id: UUID | None = None


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    mode: SearchMode = "hybrid"
    filters: SearchFilters = Field(default_factory=SearchFilters)
    k: int = Field(default=10, ge=1, le=50)
    graph_expand: bool = False
    rerank: bool = False
    min_score: float | None = None


# --- results -------------------------------------------------------------------------------


class MatchInfo(BaseModel):
    fts_rank: float | None = None
    vector_sim: float | None = None
    graph_path: str | None = (
        None  # e.g. "Voltix <- PARTY <- ENT-CON-003 <- DISCUSSES <- COL-TMS-017"
    )
    graph_anchor: str | None = None  # the resolved mention that anchored a graph ranking
    rerank: float | None = None


class DocumentHit(BaseModel):
    doc_id: str
    title: str
    sub_type: SubType
    category: Category
    source_system: str
    source_url: str
    format: Format
    people: dict[Role, list[str]] = Field(default_factory=dict)  # role -> display names
    event_at: datetime
    container: str
    topics: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    snippet: str = ""
    score: float
    match: MatchInfo = Field(default_factory=MatchInfo)


class ChunkHit(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    sub_type: SubType
    category: Category
    text: str
    section_path: str = ""
    char_start: int
    char_end: int
    speakers: list[str] = Field(default_factory=list)
    event_at: datetime | None = None
    score: float
    match: MatchInfo = Field(default_factory=MatchInfo)


class DocumentResults(BaseModel):
    hits: list[DocumentHit]
    total_candidates: int
    latency_ms: float
    trace_id: UUID | None = None


class ChunkResults(BaseModel):
    hits: list[ChunkHit]
    latency_ms: float
    trace_id: UUID | None = None


class FacetValue(BaseModel):
    value: str
    label: str
    count: int


class FilterOptions(BaseModel):
    """Values (with counts) for every filter, restricted to documents visible to the caller."""

    people: list[FacetValue] = Field(default_factory=list)
    formats: list[FacetValue] = Field(default_factory=list)
    categories: list[FacetValue] = Field(default_factory=list)
    sub_types: list[FacetValue] = Field(default_factory=list)
    containers: list[FacetValue] = Field(default_factory=list)
    teams: list[FacetValue] = Field(default_factory=list)
    topics: list[FacetValue] = Field(default_factory=list)
    entities: list[FacetValue] = Field(default_factory=list)
    date_min: date | None = None
    date_max: date | None = None


class ResolvedRef(BaseModel):
    text: str  # the span in the query, e.g. "Priya"
    id: str  # canonical id, e.g. "person:priya.nair"
    kind: Literal["person", "entity", "topic", "container", "document"]
    type: str | None = None
    label: str
    confidence: float


class GraphPath(BaseModel):
    doc_id: str
    path: str
    hops: int
    score: float


class GraphResult(BaseModel):
    template: TemplateId
    doc_ids: list[str] = Field(default_factory=list)
    paths: list[GraphPath] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)  # people / decisions / timeline rows
    latency_ms: float = 0.0


class ActionItemView(BaseModel):
    id: str
    doc_id: str
    doc_title: str
    text: str
    owner_person_id: str | None = None
    owner_name: str | None = None
    due: date | None = None
    status: Literal["open", "done"]


class DecisionView(BaseModel):
    id: str
    doc_id: str
    doc_title: str
    text: str
    decided_by: str | None = None
    decided_at: datetime | None = None


class RetrievalError(Exception):
    """Search failed for a reason other than bad input."""


# --- functions -----------------------------------------------------------------------------


def search_documents(req: SearchRequest, ctx: AccessContext) -> DocumentResults:
    raise NotImplementedError("contract stub: implemented by the retrieval module")


def retrieve_chunks(req: SearchRequest, ctx: AccessContext) -> ChunkResults:
    raise NotImplementedError("contract stub: implemented by the retrieval module")


def list_filter_options(ctx: AccessContext) -> FilterOptions:
    raise NotImplementedError("contract stub: implemented by the retrieval module")


def resolve_mentions(text: str, ctx: AccessContext) -> list[ResolvedRef]:
    raise NotImplementedError("contract stub: implemented by the retrieval module")


def graph_query(template: TemplateId, params: dict[str, Any], ctx: AccessContext) -> GraphResult:
    raise NotImplementedError("contract stub: implemented by the retrieval module")


def list_action_items(
    ctx: AccessContext,
    *,
    owner: str | None = None,
    status: Literal["open", "done"] | None = None,
    due_from: date | None = None,
    due_to: date | None = None,
    entities: list[str] | None = None,
) -> list[ActionItemView]:
    raise NotImplementedError("contract stub: implemented by the retrieval module")


def list_decisions(
    ctx: AccessContext,
    *,
    entities: list[str] | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
    containers: list[str] | None = None,
) -> list[DecisionView]:
    raise NotImplementedError("contract stub: implemented by the retrieval module")
