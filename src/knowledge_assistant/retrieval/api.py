"""Public API of the retrieval module (spec/SPEC-retrieval.md).

Every function takes the caller's AccessContext and applies the ACL inside SQL/Cypher.
The boundary models live in `models.py` and are re-exported here unchanged.
"""

import threading
from datetime import date
from typing import Any, Literal

from knowledge_assistant.identity import AccessContext
from knowledge_assistant.platform import (
    get_embedder,
    get_engine,
    get_neo4j_driver,
    get_reranker,
)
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
from knowledge_assistant.retrieval.service import RetrievalService
from knowledge_assistant.telemetry import current_trace_id, record_retrieval, traced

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
    "RetrievalService",
    "SearchRequest",
    "TemplateId",
    "graph_query",
    "list_action_items",
    "list_decisions",
    "list_filter_options",
    "resolve_mentions",
    "retrieve_chunks",
    "search_documents",
    "set_service",
    "get_service",
]


# --- service wiring ------------------------------------------------------------------------

_service: RetrievalService | None = None
_service_lock = threading.Lock()


def get_service() -> RetrievalService:
    """The process-wide service, built lazily from the platform factories."""
    global _service
    if _service is None:
        with _service_lock:
            if _service is None:
                _service = RetrievalService.from_connections(
                    get_engine(),
                    get_neo4j_driver(),
                    get_embedder(),
                    get_reranker(),
                    record=record_retrieval,
                    trace_id=current_trace_id,
                )
    return _service


def set_service(service: RetrievalService | None) -> None:
    """Inject a service (tests, alternative wiring). `None` restores lazy default wiring."""
    global _service
    with _service_lock:
        _service = service


# --- functions -----------------------------------------------------------------------------


@traced("retrieval.search_documents")
def search_documents(req: SearchRequest, ctx: AccessContext) -> DocumentResults:
    return get_service().search_documents(req, ctx)


@traced("retrieval.retrieve_chunks")
def retrieve_chunks(req: SearchRequest, ctx: AccessContext) -> ChunkResults:
    return get_service().retrieve_chunks(req, ctx)


def list_filter_options(ctx: AccessContext) -> FilterOptions:
    raise NotImplementedError("contract stub: implemented by the retrieval module")


@traced("retrieval.resolve_mentions")
def resolve_mentions(text: str, ctx: AccessContext) -> list[ResolvedRef]:
    """Names in `text` -> canonical ids. Document refs are returned only when visible."""
    return get_service().resolve_mentions(text, ctx)


@traced("retrieval.graph_query")
def graph_query(template: TemplateId, params: dict[str, Any], ctx: AccessContext) -> GraphResult:
    """Run one fixed DATA-MODEL §9 template. Invalid params raise ValueError."""
    return get_service().graph_query(template, params, ctx)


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
