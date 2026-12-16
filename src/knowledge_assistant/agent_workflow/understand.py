"""understand_query: natural language → rewritten query, `SearchFilters`, shape, categories.

The LLM (smart tier, temperature 0) proposes mentions; names are mapped to canonical ids through
`retrieval.resolve_mentions` so filters never hold free-text names. Unresolved names stay in the
free-text query. The result is intersected with the user's own filters: it may narrow them but
never widen them.

The extracted filters are guesses. If they match no chunk the user can see while the user's own
filters do, the guesses are dropped (one cheap retrieval probe each, no LLM call) so a wrong
category or sub-type cannot hide the documents the search already found.
"""

from dataclasses import dataclass
from datetime import date

from pydantic import BaseModel, Field

from knowledge_assistant.agent_workflow.deps import AgentDeps
from knowledge_assistant.agent_workflow.models import QuestionShape
from knowledge_assistant.agent_workflow.state import AgentState, NodeResult, RelationalIntent
from knowledge_assistant.identity import AccessContext
from knowledge_assistant.platform import Message
from knowledge_assistant.retrieval import (
    AttrKey,
    Category,
    DateFilter,
    DateKind,
    LinkType,
    PersonFilter,
    RelatedFilter,
    ResolvedRef,
    RetrievalError,
    Role,
    SearchFilters,
    SearchRequest,
    SubType,
)

UNDERSTAND_MAX_TOKENS = 1200
MIN_MENTION_CONFIDENCE = 0.5
MAX_CATEGORIES = 3
SELF_REFERENCES = frozenset({"me", "my", "i", "myself", "mine"})

UNDERSTAND_SYSTEM = (
    "You turn a user's question to an enterprise knowledge assistant into a search plan.\n"
    "Today's date is {today}. The user is {user_name}; 'me', 'my' and 'I' refer to them.\n"
    "Document categories: collaboration (email threads, Teams chat threads, meeting "
    "summaries), enterprise (contracts, SOPs, reports, design docs), knowledge (GitHub "
    "READMEs, issues and pull requests, SharePoint documents, Confluence pages).\n"
    "Produce:\n"
    "- rewritten_query: a concise, self-contained search query keeping every important term.\n"
    "- question_shape: 'lookup' (find and summarize documents), 'relational' (who, what is "
    "linked, decisions, action items, timeline) or 'mixed'.\n"
    "- categories: the 1 to 3 relevant categories.\n"
    "- people: each person named, with their roles in the documents (for example 'from X' = "
    "sender, 'X attended' = attendee, 'assigned to me' = assignee). Use the name exactly as "
    "written; use 'me' for the user.\n"
    "- dates: each date constraint with its kind (event, expiry, due, effective, ...) and an "
    "inclusive from_date / to_date in YYYY-MM-DD, resolving relative dates against today.\n"
    "- sub_types, containers (channels like '#grid-ops', repos, spaces), entities (projects, "
    "organizations, systems), topics, speakers, attributes (allow-listed keys only), "
    "latest_only (only the latest version), related (a document whose related documents are "
    "wanted), relational_intents (decisions, action_items, people, related, timeline).\n"
    "Only extract what the question states. Leave a field empty when unsure.\n"
    "Reply only with JSON matching the schema."
)


class PersonMention(BaseModel):
    name: str
    roles: list[Role] = Field(default_factory=list)


class DateMention(BaseModel):
    kind: DateKind = DateKind.EVENT
    from_date: date | None = None
    to_date: date | None = None


class RelatedMention(BaseModel):
    document: str
    link_types: list[LinkType] = Field(default_factory=list)
    hops: int = Field(default=1, ge=1, le=3)


class QueryAnalysis(BaseModel):
    rewritten_query: str = Field(min_length=1, max_length=500)
    question_shape: QuestionShape = "lookup"
    categories: list[Category] = Field(min_length=1, max_length=MAX_CATEGORIES)
    people: list[PersonMention] = Field(default_factory=list)
    dates: list[DateMention] = Field(default_factory=list)
    sub_types: list[SubType] = Field(default_factory=list)
    containers: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)
    speakers: list[str] = Field(default_factory=list)
    attributes: dict[AttrKey, str | list[str]] = Field(default_factory=dict)
    latest_only: bool = False
    related: RelatedMention | None = None
    relational_intents: list[RelationalIntent] = Field(default_factory=list)


@dataclass
class Resolution:
    """Canonical-id filters extracted from the analysis, plus the names that didn't resolve."""

    filters: SearchFilters
    unresolved: list[str]


# --- pure helpers --------------------------------------------------------------------------


def _dedupe[T](items: list[T]) -> list[T]:
    return list(dict.fromkeys(items))


def best_ref(refs: list[ResolvedRef], kind: str) -> ResolvedRef | None:
    matching = [r for r in refs if r.kind == kind and r.confidence >= MIN_MENTION_CONFIDENCE]
    return max(matching, key=lambda r: r.confidence, default=None)


def to_date_filter(mention: DateMention) -> DateFilter | None:
    start, end = mention.from_date, mention.to_date
    if start is None and end is None:
        return None
    if start is not None and end is not None and start > end:
        start, end = end, start
    return DateFilter(kind=mention.kind, from_=start, to=end)


def ensure_terms_in_query(query: str, terms: list[str]) -> str:
    """Unresolved names stay searchable as free text."""
    lowered = query.lower()
    missing = [t for t in _dedupe(terms) if t.strip() and t.lower() not in lowered]
    return " ".join([query, *missing]) if missing else query


def _narrow_list[T](user: list[T], extracted: list[T]) -> list[T]:
    """User-set values win; the extraction may only pick a subset of them."""
    if not user:
        return _dedupe(extracted)
    subset = [value for value in extracted if value in user]
    return _dedupe(subset) if subset else list(user)


def narrow_filters(
    user: SearchFilters, extracted: SearchFilters, candidate_doc_ids: list[str]
) -> SearchFilters:
    """Combine user-set and extracted filters without ever widening the user's filters.

    Lists the user set can only shrink. Constraint lists that AND together (people, dates) are
    unioned, which only narrows. Scope, related, session and the user's attributes are kept.
    """
    doc_ids = _narrow_list(user.doc_ids, candidate_doc_ids) if candidate_doc_ids else user.doc_ids
    attributes = {**extracted.attributes, **user.attributes}
    return SearchFilters(
        people=[*user.people, *(p for p in extracted.people if p not in user.people)],
        dates=[*user.dates, *(d for d in extracted.dates if d not in user.dates)],
        scope=user.scope if user.scope != "global" else extracted.scope,
        formats=list(user.formats),
        categories=list(user.categories),
        sub_types=_narrow_list(user.sub_types, extracted.sub_types),
        source_systems=list(user.source_systems),
        containers=_narrow_list(user.containers, extracted.containers),
        teams=list(user.teams),
        topics=_narrow_list(user.topics, extracted.topics),
        entities=_narrow_list(user.entities, extracted.entities),
        speakers=_narrow_list(user.speakers, extracted.speakers),
        attributes=attributes,
        sensitivity=list(user.sensitivity),
        latest_only=user.latest_only or extracted.latest_only,
        related=user.related or extracted.related,
        doc_ids=doc_ids,
        session_id=user.session_id,
    )


def choose_categories(proposed: list[Category], user_categories: list[Category]) -> list[Category]:
    """1–3 categories, restricted to the user's category filter when one is set."""
    chosen = _narrow_list(user_categories, proposed)
    return chosen[:MAX_CATEGORIES] or list(Category)


# --- resolution (calls retrieval) ----------------------------------------------------------


def has_evidence(
    deps: AgentDeps,
    ctx: AccessContext,
    query: str,
    filters: SearchFilters,
    categories: list[Category],
) -> bool:
    """Whether any chunk the user can see matches `filters` within `categories`."""
    probe = SearchRequest(
        query=query,
        mode="hybrid",
        filters=filters.model_copy(update={"categories": categories}),
        k=1,
    )
    try:
        return bool(deps.retrieve_chunks(probe, ctx).hits)
    except RetrievalError:
        return True  # can't tell: keep the plan as extracted


def resolve_analysis(deps: AgentDeps, ctx: AccessContext, analysis: QueryAnalysis) -> Resolution:
    unresolved: list[str] = []

    def resolve(text: str, kind: str) -> str | None:
        ref = best_ref(deps.resolve_mentions(text, ctx), kind)
        if ref is None:
            unresolved.append(text)
            return None
        return ref.id

    def resolve_person(name: str) -> str | None:
        if name.strip().lower() in SELF_REFERENCES:
            return ctx.person_id
        return resolve(name, "person")

    people: list[PersonFilter] = []
    for mention in analysis.people:
        person_id = resolve_person(mention.name)
        if person_id is not None:
            people.append(PersonFilter(person_id=person_id, roles=_dedupe(mention.roles)))

    def resolve_all(texts: list[str], kind: str) -> list[str]:
        return _dedupe([i for t in texts if (i := resolve(t, kind)) is not None])

    related = None
    if analysis.related is not None:
        doc_id = resolve(analysis.related.document, "document")
        if doc_id is not None:
            related = RelatedFilter(
                doc_id=doc_id,
                link_types=_dedupe(analysis.related.link_types),
                hops=analysis.related.hops,
            )

    filters = SearchFilters(
        people=people,
        dates=[f for m in analysis.dates if (f := to_date_filter(m)) is not None],
        sub_types=_dedupe(analysis.sub_types),
        containers=resolve_all(analysis.containers, "container"),
        entities=resolve_all(analysis.entities, "entity"),
        topics=resolve_all(analysis.topics, "topic"),
        speakers=_dedupe([i for s in analysis.speakers if (i := resolve_person(s)) is not None]),
        attributes=analysis.attributes,
        latest_only=analysis.latest_only,
        related=related,
    )
    return Resolution(filters=filters, unresolved=unresolved)


def analyze(deps: AgentDeps, state: AgentState) -> QueryAnalysis:
    system = UNDERSTAND_SYSTEM.format(
        today=deps.today().isoformat(), user_name=state.user.display_name
    )
    prompt = f"Question:\n{state.query}"
    if state.review_instruction:
        prompt += f"\n\nReviewer instruction for this plan:\n{state.review_instruction}"
    result = deps.llm.complete(
        [Message(role="system", content=system), Message(role="user", content=prompt)],
        tier="smart",
        temperature=0.0,
        max_tokens=UNDERSTAND_MAX_TOKENS,
        response_model=QueryAnalysis,
    )
    return result.parsed


@dataclass(frozen=True)
class UnderstandQueryNode:
    deps: AgentDeps

    def __call__(self, state: AgentState) -> NodeResult:
        analysis = analyze(self.deps, state)
        resolution = resolve_analysis(self.deps, state.user, analysis)
        filters = narrow_filters(state.user_filters, resolution.filters, state.candidate_doc_ids)
        categories = choose_categories(analysis.categories, state.user_filters.categories)
        rewritten = ensure_terms_in_query(analysis.rewritten_query, resolution.unresolved)
        relaxed = False
        if not has_evidence(self.deps, state.user, rewritten, filters, categories):
            user_only = narrow_filters(state.user_filters, SearchFilters(), state.candidate_doc_ids)
            all_categories = choose_categories([], state.user_filters.categories)
            if has_evidence(self.deps, state.user, rewritten, user_only, all_categories):
                filters, categories, relaxed = user_only, all_categories, True
        summary = f"{analysis.question_shape} question → {', '.join(map(str, categories))}"
        if resolution.unresolved:
            summary += f"; {len(resolution.unresolved)} unresolved name(s) kept as text"
        if relaxed:
            summary += "; extracted filters matched nothing, so only your filters are used"
        return NodeResult(
            update={
                "rewritten_query": rewritten,
                "question_shape": analysis.question_shape,
                "relational_intents": _dedupe(analysis.relational_intents),
                "filters": filters,
                "categories": categories,
                "review_instruction": None,
            },
            summary=summary,
            output={
                "question_shape": analysis.question_shape,
                "categories": [str(c) for c in categories],
                "filters": filters.model_dump(mode="json", exclude_defaults=True),
                "unresolved_mentions": len(resolution.unresolved),
                "relaxed_filters": relaxed,
            },
            hyperparams={"tier": "smart", "temperature": 0.0},
        )
