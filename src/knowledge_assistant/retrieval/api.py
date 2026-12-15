"""Public API of the retrieval module (spec/SPEC-retrieval.md).

Every function takes the caller's AccessContext and applies the ACL inside SQL/Cypher.
The boundary models live in `models.py` and are re-exported here unchanged.
"""

from datetime import date
from typing import Any, Literal

from knowledge_assistant.identity import AccessContext
from knowledge_assistant.retrieval.models import (
    ActionItemView,
    AttrKey,
    ChunkHit,
    ChunkResults,
    DateFilter,
    DecisionView,
    DocumentHit,
    DocumentResults,
    FacetValue,
    FilterOptions,
    GraphPath,
    GraphResult,
    MatchInfo,
    PersonFilter,
    RelatedFilter,
    ResolvedRef,
    RetrievalError,
    Scope,
    SearchFilters,
    SearchMode,
    SearchRequest,
    TemplateId,
)

__all__ = [
    "ActionItemView",
    "AttrKey",
    "ChunkHit",
    "ChunkResults",
    "DateFilter",
    "DecisionView",
    "DocumentHit",
    "DocumentResults",
    "FacetValue",
    "FilterOptions",
    "GraphPath",
    "GraphResult",
    "MatchInfo",
    "PersonFilter",
    "RelatedFilter",
    "ResolvedRef",
    "RetrievalError",
    "Scope",
    "SearchFilters",
    "SearchMode",
    "SearchRequest",
    "TemplateId",
    "graph_query",
    "list_action_items",
    "list_decisions",
    "list_filter_options",
    "resolve_mentions",
    "retrieve_chunks",
    "search_documents",
]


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
