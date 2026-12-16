"""RetrievalService pipeline with an in-memory repository (no database, no model)."""

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import pytest

from knowledge_assistant.identity import AccessContext
from knowledge_assistant.ingestion import RegistryMatch
from knowledge_assistant.platform import FakeEmbedder, FakeReranker
from knowledge_assistant.retrieval import cypher
from knowledge_assistant.retrieval.filters import CompiledFilters
from knowledge_assistant.retrieval.graph import GraphTemplates
from knowledge_assistant.retrieval.models import SearchFilters, SearchRequest
from knowledge_assistant.retrieval.repository import (
    ActionItemRow,
    ChunkRow,
    ChunkScore,
    DecisionRow,
    DocRow,
    FacetData,
)
from knowledge_assistant.retrieval.service import RetrievalService, StageTimer
from knowledge_assistant.telemetry import RetrievalEvent

CTX = AccessContext(
    user_id=UUID(int=1),
    username="priya.nair",
    person_id="person:priya.nair",
    display_name="Priya Nair",
    team_ids=frozenset({"legal-procurement"}),
    access_item_ids=frozenset({"mtg-voltix-renewal"}),
)
WHEN = datetime(2026, 2, 10, 9, tzinfo=UTC)


def _doc(doc_id: str) -> DocRow:
    return DocRow(
        doc_id=doc_id,
        title=f"title {doc_id}",
        sub_type="meeting",
        category="collaboration",
        source_system="teams_meetings",
        source_url=f"https://example/{doc_id}",
        format="md",
        event_at=WHEN,
        container_id="series-voltix-renewal",
        topic_ids=["topic:pricing"],
        entity_ids=["org:voltix"],
        people={"organizer": ["Priya Nair"]},
    )


class FakeRepo:
    """Records calls; returns canned rankings. Every method receives the compiled filters."""

    def __init__(self) -> None:
        self.fts = [ChunkScore("c1", "D1", 0.9), ChunkScore("c3", "D2", 0.4)]
        self.sem = [ChunkScore("c2", "D1", 0.8), ChunkScore("c4", "D3", 0.7)]
        self.calls: list[str] = []
        self.wheres: list[CompiledFilters] = []
        self.supersedes: list[tuple[str, str]] = []
        self.hidden: set[str] = set()
        self.texts: dict[str, str] = {}

    def fts_chunks(self, query: str, where: CompiledFilters, limit: int) -> list[ChunkScore]:
        self.calls.append(f"fts:{limit}")
        self.wheres.append(where)
        return self.fts[:limit]

    def semantic_chunks(
        self, vector: Sequence[float], where: CompiledFilters, limit: int
    ) -> list[ChunkScore]:
        self.calls.append(f"semantic:{limit}")
        self.wheres.append(where)
        assert len(vector) == 384
        return self.sem[:limit]

    def best_chunks_for_docs(
        self, doc_ids: Sequence[str], where: CompiledFilters, *, vector: Any
    ) -> list[ChunkScore]:
        self.calls.append("best")
        return [ChunkScore(f"b-{d}", d, 0.1) for d in doc_ids if d not in self.hidden]

    def headlines(
        self, query: str, chunk_ids: Sequence[str], where: CompiledFilters
    ) -> dict[str, str]:
        return {c: f"<b>{query}</b> in {c}" for c in chunk_ids}

    def chunk_rows(self, chunk_ids: Sequence[str], where: CompiledFilters) -> dict[str, ChunkRow]:
        owner = {c.chunk_id: c.doc_id for c in [*self.fts, *self.sem]}
        return {
            c: ChunkRow(
                c, owner.get(c, c[2:]), self.texts.get(c, f"text of {c}"), "s", 0, 10, ["p"], WHEN
            )
            for c in chunk_ids
        }

    def doc_rows(self, doc_ids: Sequence[str], where: CompiledFilters) -> dict[str, DocRow]:
        return {d: _doc(d) for d in doc_ids if d not in self.hidden}

    def supersedes_pairs(
        self, doc_ids: Sequence[str], where: CompiledFilters
    ) -> list[tuple[str, str]]:
        return [p for p in self.supersedes if p[0] in doc_ids and p[1] in doc_ids]

    def visible_doc_ids(self, doc_ids: Sequence[str], where: CompiledFilters) -> set[str]:
        return {d for d in doc_ids if d not in self.hidden}


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        self.now += 0.001
        return self.now


@pytest.fixture
def repo() -> FakeRepo:
    return FakeRepo()


@pytest.fixture
def events() -> list[RetrievalEvent]:
    return []


class GraphRunnerFake:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.responses: list[list[dict[str, Any]]] = []

    def __call__(self, query: str, params: Any) -> list[dict[str, Any]]:
        self.calls.append((query, dict(params)))
        return self.responses.pop(0) if self.responses else []


@pytest.fixture
def graph_runner() -> GraphRunnerFake:
    return GraphRunnerFake()


class Registry:
    def __init__(self) -> None:
        self.matches: dict[str, list[RegistryMatch]] = {}

    def __call__(
        self, name: str, *, kind: str | None = None, limit: int = 5
    ) -> list[RegistryMatch]:
        return self.matches.get(name, [])


class FakeOutcomes:
    def __init__(self) -> None:
        self.wheres: list[CompiledFilters] = []
        self.kwargs: dict[str, Any] = {}

    def filter_options(self, where: CompiledFilters) -> FacetData:
        self.wheres.append(where)
        return FacetData(
            {"sub_types": [("meeting", "meeting", 3)], "people": [("person:x", "X", 2)]},
            WHEN,
            WHEN,
        )

    def action_items(self, where: CompiledFilters, **kwargs: Any) -> list[ActionItemRow]:
        self.wheres.append(where)
        self.kwargs = kwargs
        return [ActionItemRow("1", "D1", "t", "send draft", "person:x", "X", None, "open")]

    def decisions(self, where: CompiledFilters, **kwargs: Any) -> list[DecisionRow]:
        self.wheres.append(where)
        self.kwargs = kwargs
        return [DecisionRow("7", "D1", "t", "go with Voltix", "Priya Nair", WHEN)]


@pytest.fixture
def outcomes() -> FakeOutcomes:
    return FakeOutcomes()


@pytest.fixture
def registry() -> Registry:
    return Registry()


@pytest.fixture
def service(
    repo: FakeRepo,
    events: list[RetrievalEvent],
    graph_runner: GraphRunnerFake,
    registry: Registry,
    outcomes: FakeOutcomes,
) -> RetrievalService:
    return RetrievalService(
        repo,  # duck-typed fake repository
        GraphTemplates(graph_runner),
        FakeEmbedder(384),
        reranker=FakeReranker(),
        outcomes=outcomes,
        record=events.append,
        trace_id=lambda: UUID(int=7),
        registry_search=registry,
        clock=Clock(),
    )


def test_fts_mode_ranks_by_ts_rank_and_snippets_with_headline(
    service: RetrievalService, repo: FakeRepo
) -> None:
    out = service.search_documents(SearchRequest(query="voltix", mode="fts", k=5), CTX)
    assert [h.doc_id for h in out.hits] == ["D1", "D2"]
    assert out.hits[0].score == 0.9
    assert out.hits[0].snippet.startswith("<b>voltix</b>")
    assert not any(c.startswith("semantic") for c in repo.calls)
    assert out.trace_id == UUID(int=7)


def test_semantic_mode_overfetches_k_times_four(service: RetrievalService, repo: FakeRepo) -> None:
    out = service.search_documents(SearchRequest(query="voltix", mode="semantic", k=3), CTX)
    assert "semantic:12" in repo.calls
    assert [h.doc_id for h in out.hits] == ["D1", "D3"]
    assert out.hits[0].match.vector_sim == 0.8


def test_hybrid_fuses_with_rrf(service: RetrievalService) -> None:
    out = service.search_documents(SearchRequest(query="voltix", k=10), CTX)
    assert out.hits[0].doc_id == "D1"
    assert out.hits[0].score == pytest.approx(2 / 61)
    assert out.total_candidates == 3


def test_every_stage_receives_acl_first_filters(service: RetrievalService, repo: FakeRepo) -> None:
    service.search_documents(SearchRequest(query="q", filters=SearchFilters(teams=["x"])), CTX)
    assert repo.wheres
    for where in repo.wheres:
        assert "access_item_ids" in str(where.doc_clauses[0])


def test_hydration_drops_docs_the_acl_recheck_hides(
    service: RetrievalService, repo: FakeRepo
) -> None:
    repo.hidden = {"D1"}
    out = service.search_documents(SearchRequest(query="voltix", mode="fts"), CTX)
    assert [h.doc_id for h in out.hits] == ["D2"]


def test_chunks_are_returned_with_citation_anchors(service: RetrievalService) -> None:
    out = service.retrieve_chunks(SearchRequest(query="voltix", mode="fts", k=2), CTX)
    assert [h.chunk_id for h in out.hits] == ["c1", "c3"]
    assert out.hits[0].text == "text of c1"
    assert out.hits[0].char_end == 10


def test_min_score_and_k(service: RetrievalService) -> None:
    out = service.search_documents(
        SearchRequest(query="voltix", mode="fts", k=1, min_score=0.5), CTX
    )
    assert [h.doc_id for h in out.hits] == ["D1"]


def test_telemetry_event_has_stage_latencies(
    service: RetrievalService, events: list[RetrievalEvent]
) -> None:
    service.search_documents(SearchRequest(query="voltix", k=10), CTX)
    (event,) = events
    assert event.mode == "hybrid"
    assert event.returned_doc_ids[0] == "D1"
    assert {"embed", "fts", "semantic", "fuse", "hydrate", "total"} <= set(
        event.latency_ms_by_stage
    )


def test_stage_timer_accumulates() -> None:
    timer = StageTimer(Clock())
    with timer.stage("a"):
        pass
    with timer.stage("a"):
        pass
    assert timer.stages["a"] == pytest.approx(2.0)


def test_graph_query_is_recorded(
    service: RetrievalService, events: list[RetrievalEvent], graph_runner: GraphRunnerFake
) -> None:
    result = service.graph_query("version_chain", {"doc_id": "D1"}, CTX)
    assert result.template == "version_chain"
    assert graph_runner.calls[0][1]["acl"] == sorted(CTX.access_item_ids)
    assert events[-1].mode == "graph:version_chain"


VOLTIX = RegistryMatch(id="org:voltix", kind="entity", type="org", label="Voltix", score=1.0)


def _entity_record(doc_id: str) -> dict[str, Any]:
    return {
        "doc_id": doc_id,
        "title": doc_id,
        "sub_type": "contract",
        "event_at": None,
        "rel": "PARTY",
        "role": "counterparty",
        "anchor": "Voltix",
        "confidence": 1.0,
    }


def test_hybrid_adds_a_graph_anchored_ranking_through_the_sql_filters(
    service: RetrievalService,
    repo: FakeRepo,
    registry: Registry,
    graph_runner: GraphRunnerFake,
) -> None:
    registry.matches["Voltix"] = [VOLTIX]
    graph_runner.responses = [[_entity_record("D9"), _entity_record("HIDDEN")]]
    repo.hidden = {"HIDDEN"}  # visible in the graph fake, filtered out by SQL
    out = service.search_documents(SearchRequest(query="renewal terms with Voltix"), CTX)
    ids = [h.doc_id for h in out.hits]
    assert "D9" in ids
    assert "HIDDEN" not in ids
    d9 = next(h for h in out.hits if h.doc_id == "D9")
    assert d9.match.graph_anchor == "Voltix"
    assert d9.match.graph_path == "Voltix <- PARTY <- D9"
    assert graph_runner.calls[0][0] == cypher.DOCS_BY_ENTITY
    assert "best" in repo.calls


def test_graph_anchor_is_hybrid_only(
    service: RetrievalService, registry: Registry, graph_runner: GraphRunnerFake
) -> None:
    registry.matches["Voltix"] = [VOLTIX]
    service.search_documents(SearchRequest(query="Voltix", mode="semantic"), CTX)
    assert graph_runner.calls == []


def test_graph_failure_degrades_to_two_signals(
    service: RetrievalService, registry: Registry, graph_runner: GraphRunnerFake
) -> None:
    from knowledge_assistant.retrieval.models import RetrievalError

    def boom(query: str, params: Any) -> list[dict[str, Any]]:
        raise RetrievalError("graph query failed: ServiceUnavailable")

    registry.matches["Voltix"] = [VOLTIX]
    service._graph._run = boom  # simulate Neo4j being down
    out = service.search_documents(SearchRequest(query="Voltix"), CTX)
    assert out.hits


def test_resolve_mentions_is_recorded(
    service: RetrievalService, registry: Registry, events: list[RetrievalEvent]
) -> None:
    registry.matches["Voltix"] = [VOLTIX]
    refs = service.resolve_mentions("contracts with Voltix", CTX)
    assert [r.id for r in refs] == ["org:voltix"]
    assert events[-1].mode == "mentions"


def _link(src: str, dst: str, rel: str = "DISCUSSES") -> dict[str, Any]:
    return {"src": src, "rel": rel, "forward": False, "dst": dst, "sub_type": "teams_thread"}


def test_graph_expansion_adds_filtered_neighbours_with_decayed_scores(
    service: RetrievalService, repo: FakeRepo, graph_runner: GraphRunnerFake
) -> None:
    # hop 1: links, shared; hop 2: links, shared
    graph_runner.responses = [[_link("D1", "N1"), _link("D1", "NHIDDEN")], [], [], []]
    repo.hidden = {"NHIDDEN"}
    out = service.search_documents(
        SearchRequest(query="voltix", mode="fts", k=10, graph_expand=True), CTX
    )
    by_id = {h.doc_id: h for h in out.hits}
    assert "NHIDDEN" not in by_id
    assert by_id["N1"].score == pytest.approx(0.9 * 0.5 * 0.9)
    assert by_id["N1"].match.graph_path == "D1 <- DISCUSSES <- N1"
    seeds = graph_runner.calls[0][1]["frontier"]
    assert seeds == ["D1", "D2"]  # top-5 seeds (only two candidates here)
    assert graph_runner.calls[1][1]["max_degree"] == 50


def test_graph_expansion_failure_keeps_the_seed_results(
    service: RetrievalService, graph_runner: GraphRunnerFake
) -> None:
    from knowledge_assistant.retrieval.models import RetrievalError

    def boom(query: str, params: Any) -> list[dict[str, Any]]:
        raise RetrievalError("graph query failed: TransientError")

    service._graph._run = boom
    out = service.search_documents(
        SearchRequest(query="voltix", mode="fts", graph_expand=True), CTX
    )
    assert [h.doc_id for h in out.hits] == ["D1", "D2"]


def test_rerank_orders_by_cross_encoder_score(service: RetrievalService, repo: FakeRepo) -> None:
    repo.texts = {"c1": "nothing relevant", "c3": "voltix renewal notice"}
    out = service.search_documents(
        SearchRequest(query="voltix renewal", mode="fts", k=5, rerank=True), CTX
    )
    assert [h.doc_id for h in out.hits] == ["D2", "D1"]
    assert out.hits[0].match.rerank == 1.0
    assert "fts:30" in repo.calls  # pool = max(3k, 30) with k=5


def test_superseded_doc_is_demoted(service: RetrievalService, repo: FakeRepo) -> None:
    repo.fts = [ChunkScore("c1", "OLD", 0.9), ChunkScore("c3", "NEW", 0.6)]
    repo.supersedes = [("NEW", "OLD")]
    out = service.search_documents(SearchRequest(query="sop", mode="fts"), CTX)
    assert [h.doc_id for h in out.hits] == ["NEW", "OLD"]
    assert out.hits[1].score == pytest.approx(0.45)


def test_chunk_mode_supports_expand_rerank_and_demotion(
    service: RetrievalService, repo: FakeRepo, graph_runner: GraphRunnerFake
) -> None:
    graph_runner.responses = [[_link("D1", "N1")], [], [], []]
    out = service.retrieve_chunks(
        SearchRequest(query="voltix", mode="fts", graph_expand=True, rerank=True), CTX
    )
    assert {h.doc_id for h in out.hits} >= {"D1", "N1"}
    assert all(h.match.rerank is not None for h in out.hits)


def test_filter_options_are_acl_scoped_and_recorded(
    service: RetrievalService, outcomes: FakeOutcomes, events: list[RetrievalEvent]
) -> None:
    options = service.list_filter_options(CTX)
    assert options.sub_types[0].count == 3
    assert options.people[0].label == "X"
    assert options.date_min == WHEN.date()
    assert "access_item_ids" in str(outcomes.wheres[0].doc_clauses[0])
    assert events[-1].mode == "facets"


def test_action_items_and_decisions_map_rows_to_views(
    service: RetrievalService, outcomes: FakeOutcomes, events: list[RetrievalEvent]
) -> None:
    items = service.list_action_items(CTX, owner="person:x", status="open")
    assert items[0].owner_name == "X"
    assert items[0].status == "open"
    assert outcomes.kwargs["owner"] == "person:x"
    assert outcomes.kwargs["entities"] == []
    assert events[-1].mode == "action_items"
    decisions = service.list_decisions(CTX, entities=["org:voltix"])
    assert decisions[0].decided_by == "Priya Nair"
    assert outcomes.kwargs["entities"] == ["org:voltix"]
    assert events[-1].returned_doc_ids == ["D1"]
