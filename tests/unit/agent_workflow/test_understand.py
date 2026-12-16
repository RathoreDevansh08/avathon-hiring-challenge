"""T7.3: understand_query → canonical-id filters, shape, categories; never widens user filters."""

from collections.abc import Callable
from datetime import date
from typing import Any, Literal

from knowledge_assistant.agent_workflow.deps import AgentDeps
from knowledge_assistant.agent_workflow.state import AgentState
from knowledge_assistant.agent_workflow.understand import (
    DateMention,
    PersonMention,
    QueryAnalysis,
    RelatedMention,
    UnderstandQueryNode,
    choose_categories,
    ensure_terms_in_query,
    narrow_filters,
    to_date_filter,
)
from knowledge_assistant.identity import AccessContext
from knowledge_assistant.platform import FakeLLM
from knowledge_assistant.retrieval import (
    Category,
    DateKind,
    LinkType,
    PersonFilter,
    ResolvedRef,
    Role,
    SearchFilters,
    SubType,
)

RefKind = Literal["person", "entity", "topic", "container", "document"]


def _ref(text: str, ref_id: str, kind: RefKind, confidence: float = 0.9) -> ResolvedRef:
    return ResolvedRef(text=text, id=ref_id, kind=kind, label=text, confidence=confidence)


def _run(
    make_deps: Callable[..., AgentDeps],
    ctx: AccessContext,
    analysis: QueryAnalysis,
    *,
    user_filters: SearchFilters | None = None,
    candidate_doc_ids: list[str] | None = None,
) -> tuple[dict[str, Any], FakeLLM]:
    llm = FakeLLM({"Question:\n": analysis})
    state = AgentState(
        thread_id="t",
        user=ctx,
        query="the question",
        user_filters=user_filters or SearchFilters(),
        candidate_doc_ids=candidate_doc_ids or [],
    )
    return UnderstandQueryNode(make_deps(llm=llm))(state).update, llm


def test_names_resolve_to_canonical_ids_with_roles_and_date_kinds(
    ctx: AccessContext, make_deps: Callable[..., AgentDeps], retrieval: Any
) -> None:
    retrieval.mentions = {
        "Rahul": _ref("Rahul", "person:rahul.mehta", "person"),
        "Voltix": _ref("Voltix", "org:voltix", "entity"),
        "#grid-ops": _ref("#grid-ops", "chan:grid-ops", "container"),
        "the Voltix contract": _ref("the Voltix contract", "ENT-CON-003", "document"),
    }
    analysis = QueryAnalysis(
        rewritten_query="meetings about Voltix",
        question_shape="mixed",
        categories=[Category.COLLABORATION],
        people=[
            PersonMention(name="Rahul", roles=[Role.ATTENDEE]),
            PersonMention(name="me", roles=[Role.ASSIGNEE]),
        ],
        dates=[DateMention(kind=DateKind.EXPIRY, to_date=date(2026, 6, 1))],
        sub_types=[SubType.MEETING],
        containers=["#grid-ops"],
        entities=["Voltix"],
        related=RelatedMention(document="the Voltix contract", link_types=[LinkType.DISCUSSES]),
        latest_only=True,
    )

    update, llm = _run(make_deps, ctx, analysis)

    filters: SearchFilters = update["filters"]
    assert filters.people == [
        PersonFilter(person_id="person:rahul.mehta", roles=[Role.ATTENDEE]),
        PersonFilter(person_id=ctx.person_id, roles=[Role.ASSIGNEE]),
    ]
    assert filters.dates[0].kind == DateKind.EXPIRY
    assert filters.dates[0].to == date(2026, 6, 1)
    assert filters.entities == ["org:voltix"]
    assert filters.containers == ["chan:grid-ops"]
    assert filters.related is not None
    assert filters.related.doc_id == "ENT-CON-003"
    assert filters.latest_only is True
    assert update["question_shape"] == "mixed"
    assert update["categories"] == [Category.COLLABORATION]
    assert (llm.calls[0].tier, llm.calls[0].temperature) == ("smart", 0.0)
    assert "2026-12-15" in llm.calls[0].messages[0].content  # relative dates vs. today


def test_unresolved_names_stay_in_the_free_text_query(
    ctx: AccessContext, make_deps: Callable[..., AgentDeps]
) -> None:
    analysis = QueryAnalysis(
        rewritten_query="emails last week",
        categories=[Category.COLLABORATION],
        people=[PersonMention(name="Zed Unknown", roles=[Role.SENDER])],
    )

    update, _ = _run(make_deps, ctx, analysis)

    assert update["filters"].people == []
    assert "Zed Unknown" in update["rewritten_query"]


def test_low_confidence_mentions_are_not_used(
    ctx: AccessContext, make_deps: Callable[..., AgentDeps], retrieval: Any
) -> None:
    retrieval.mentions = {"Atlas": _ref("Atlas", "proj:atlas", "entity", confidence=0.2)}
    analysis = QueryAnalysis(
        rewritten_query="Atlas status", categories=[Category.KNOWLEDGE], entities=["Atlas"]
    )

    update, _ = _run(make_deps, ctx, analysis)

    assert update["filters"].entities == []


def test_user_filters_are_never_widened(
    ctx: AccessContext, make_deps: Callable[..., AgentDeps]
) -> None:
    user = SearchFilters(
        sub_types=[SubType.CONTRACT],
        categories=[Category.ENTERPRISE],
        scope="team",
        attributes={"contract.status": "active"},
    )
    analysis = QueryAnalysis(
        rewritten_query="contracts and emails",
        categories=[Category.ENTERPRISE, Category.COLLABORATION],
        sub_types=[SubType.CONTRACT, SubType.EMAIL_THREAD],
        attributes={"contract.status": "expired"},
    )

    update, _ = _run(make_deps, ctx, analysis, user_filters=user)

    filters: SearchFilters = update["filters"]
    assert filters.sub_types == [SubType.CONTRACT]
    assert filters.scope == "team"
    assert filters.attributes == {"contract.status": "active"}
    assert update["categories"] == [Category.ENTERPRISE]


def test_candidate_doc_ids_restrict_the_search(
    ctx: AccessContext, make_deps: Callable[..., AgentDeps]
) -> None:
    analysis = QueryAnalysis(rewritten_query="summarize", categories=[Category.ENTERPRISE])

    update, _ = _run(make_deps, ctx, analysis, candidate_doc_ids=["D1", "D2"])

    assert update["filters"].doc_ids == ["D1", "D2"]


def test_guessed_filters_are_dropped_when_they_match_no_accessible_chunk(
    ctx: AccessContext,
    make_deps: Callable[..., AgentDeps],
    retrieval: Any,
    make_chunk: Callable[..., Any],
) -> None:
    # The plan lives in a knowledge doc; the LLM guessed "enterprise report" and would see nothing.
    retrieval.chunks = [
        make_chunk("c1", "KNW-SHP-013", "Lakeside maintenance plan", category=Category.KNOWLEDGE)
    ]
    analysis = QueryAnalysis(
        rewritten_query="latest maintenance plan for Lakeside Substation",
        categories=[Category.ENTERPRISE],
        sub_types=[SubType.REPORT],
        latest_only=True,
    )

    update, _ = _run(make_deps, ctx, analysis, candidate_doc_ids=["KNW-SHP-013"])

    filters: SearchFilters = update["filters"]
    assert Category.KNOWLEDGE in update["categories"]
    assert filters.sub_types == []
    assert filters.latest_only is False
    assert filters.doc_ids == ["KNW-SHP-013"]


def test_relaxing_keeps_the_users_own_filters(
    ctx: AccessContext,
    make_deps: Callable[..., AgentDeps],
    retrieval: Any,
    make_chunk: Callable[..., Any],
) -> None:
    retrieval.chunks = [make_chunk("c1", "D1", "text", category=Category.KNOWLEDGE)]
    user = SearchFilters(scope="team", categories=[Category.KNOWLEDGE, Category.ENTERPRISE])
    analysis = QueryAnalysis(
        rewritten_query="q", categories=[Category.ENTERPRISE], sub_types=[SubType.REPORT]
    )

    update, _ = _run(make_deps, ctx, analysis, user_filters=user)

    assert update["filters"].scope == "team"
    assert update["filters"].sub_types == []
    assert update["categories"] == [Category.KNOWLEDGE, Category.ENTERPRISE]


def test_guessed_filters_are_kept_when_relaxing_finds_nothing_either(
    ctx: AccessContext, make_deps: Callable[..., AgentDeps], retrieval: Any
) -> None:
    retrieval.chunks = []
    analysis = QueryAnalysis(
        rewritten_query="q", categories=[Category.ENTERPRISE], sub_types=[SubType.REPORT]
    )

    update, _ = _run(make_deps, ctx, analysis)

    assert update["filters"].sub_types == [SubType.REPORT]
    assert update["categories"] == [Category.ENTERPRISE]


def test_narrow_filters_only_shrinks_user_lists() -> None:
    user = SearchFilters(entities=["org:voltix", "proj:atlas"], doc_ids=["D1"])
    extracted = SearchFilters(entities=["org:voltix", "org:other"])

    narrowed = narrow_filters(user, extracted, candidate_doc_ids=["D1", "D9"])

    assert narrowed.entities == ["org:voltix"]
    assert narrowed.doc_ids == ["D1"]


def test_choose_categories_respects_user_categories_and_limits() -> None:
    assert choose_categories([Category.KNOWLEDGE], [Category.ENTERPRISE]) == [Category.ENTERPRISE]
    assert choose_categories([Category.KNOWLEDGE, Category.KNOWLEDGE], []) == [Category.KNOWLEDGE]


def test_date_mentions_are_normalized() -> None:
    swapped = to_date_filter(
        DateMention(kind=DateKind.DUE, from_date=date(2026, 12, 20), to_date=date(2026, 12, 14))
    )

    assert swapped is not None
    assert (swapped.from_, swapped.to) == (date(2026, 12, 14), date(2026, 12, 20))
    assert to_date_filter(DateMention()) is None


def test_ensure_terms_in_query_appends_missing_terms_once() -> None:
    assert ensure_terms_in_query("notes from zed", ["Zed", "Kim", "Kim"]) == "notes from zed Kim"
