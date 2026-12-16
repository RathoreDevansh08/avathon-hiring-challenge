"""Category specialist agents (collaboration / enterprise / knowledge), run in parallel.

Each agent retrieves chunks with `filters ∧ category` and its `CategoryConfig`. For relational or
mixed questions it may also call up to `MAX_GRAPH_CALLS` allow-listed structured tools
(`graph_query` templates, `list_action_items`, `list_decisions`) whose parameters come only from
the validated filters — the LLM never writes queries. Documents found by those tools join the
context through a second ACL-filtered chunk retrieval. The LLM then extracts findings strictly
from the numbered evidence it was given.
"""

from dataclasses import dataclass, field
from datetime import date
from typing import Any

import structlog
from pydantic import BaseModel, Field

from knowledge_assistant.agent_workflow.configs import clamp_config
from knowledge_assistant.agent_workflow.deps import AgentDeps
from knowledge_assistant.agent_workflow.models import CategoryConfig, Finding
from knowledge_assistant.agent_workflow.state import (
    AgentState,
    ChunkRef,
    NodeResult,
    RelationalIntent,
)
from knowledge_assistant.identity import AccessContext
from knowledge_assistant.platform import Message
from knowledge_assistant.retrieval import (
    Category,
    ChunkHit,
    DateKind,
    RetrievalError,
    Role,
    SearchFilters,
    SearchRequest,
    TemplateId,
)

log = structlog.get_logger(__name__)

MAX_GRAPH_CALLS = 3
MAX_QUERY_CHARS = 500
MAX_FINDINGS = 8
EXTRACT_MAX_TOKENS = 1200
EVIDENCE_CHARS = 1200
OWNER_ROLES = frozenset({Role.ASSIGNEE, Role.OWNER})

EXTRACT_SYSTEM = (
    "You are a {category} specialist for an enterprise knowledge assistant. Extract the "
    "findings that help answer the question, using ONLY the numbered evidence provided. Every "
    "finding must cite the evidence it comes from: passage ids like 'c1' in chunk_refs and "
    "fact ids like 'g1' in graph_refs. Do not use outside knowledge. If nothing in the evidence "
    "is relevant, return an empty list. Answer style for this category: {style}.\n"
    "Reply only with JSON matching the schema."
)


class ExtractedFinding(BaseModel):
    claim: str = Field(min_length=1, max_length=1000)
    chunk_refs: list[str] = Field(default_factory=list)
    graph_refs: list[str] = Field(default_factory=list)
    confidence: float = 0.5


class ExtractedFindings(BaseModel):
    findings: list[ExtractedFinding] = Field(default_factory=list)


@dataclass
class GraphEvidence:
    facts: list[str] = field(default_factory=list)
    doc_ids: list[str] = field(default_factory=list)
    calls: list[str] = field(default_factory=list)


# --- pure helpers --------------------------------------------------------------------------


def to_chunk_ref(hit: ChunkHit) -> ChunkRef:
    return ChunkRef(
        chunk_id=hit.chunk_id,
        doc_id=hit.doc_id,
        title=hit.title,
        category=hit.category,
        text=hit.text,
        section_path=hit.section_path,
        score=hit.score,
    )


def category_filters(filters: SearchFilters, category: Category) -> SearchFilters:
    """filters ∧ category."""
    return filters.model_copy(update={"categories": [category]})


def date_range(filters: SearchFilters, *kinds: DateKind) -> tuple[date | None, date | None]:
    for date_filter in filters.dates:
        if not kinds or date_filter.kind in kinds:
            return date_filter.from_, date_filter.to
    return None, None


def plan_graph_calls(
    intents: list[RelationalIntent], filters: SearchFilters
) -> list[RelationalIntent]:
    """The tools to call (≤ MAX_GRAPH_CALLS), skipping ones whose required ids are missing."""
    if not intents:
        intents = ["related"] if filters.related else ["decisions"] if filters.entities else []
    possible: list[RelationalIntent] = []
    for intent in dict.fromkeys(intents):
        if intent in ("people", "timeline") and not (filters.entities or filters.related):
            continue
        if intent == "timeline" and not filters.entities:
            continue
        if intent == "related" and filters.related is None:
            continue
        possible.append(intent)
    return possible[:MAX_GRAPH_CALLS]


def action_item_owner(filters: SearchFilters) -> str | None:
    for person in filters.people:
        if not person.roles or OWNER_ROLES & set(person.roles):
            return person.person_id
    return None


def render_evidence(chunks: list[ChunkRef], facts: list[str]) -> str:
    parts = [
        f"[c{i}] {c.title}{f' / {c.section_path}' if c.section_path else ''}\n"
        f"{c.text[:EVIDENCE_CHARS]}"
        for i, c in enumerate(chunks, start=1)
    ]
    parts += [f"[g{i}] {fact}" for i, fact in enumerate(facts, start=1)]
    return "\n\n".join(parts)


def to_findings(
    extracted: ExtractedFindings, category: Category, chunks: list[ChunkRef], facts: list[str]
) -> list[Finding]:
    """Map evidence ids back to chunk ids / facts; drop findings without valid evidence."""
    findings: list[Finding] = []
    for item in extracted.findings[:MAX_FINDINGS]:
        chunk_ids = [
            chunks[i - 1].chunk_id
            for ref in item.chunk_refs
            if (i := _ref_index(ref, "c")) is not None and 1 <= i <= len(chunks)
        ]
        graph_evidence = [
            facts[i - 1]
            for ref in item.graph_refs
            if (i := _ref_index(ref, "g")) is not None and 1 <= i <= len(facts)
        ]
        if not chunk_ids and not graph_evidence:
            continue
        findings.append(
            Finding(
                category=category,
                claim=item.claim.strip(),
                chunk_ids=list(dict.fromkeys(chunk_ids)),
                graph_evidence=list(dict.fromkeys(graph_evidence)),
                confidence=min(max(item.confidence, 0.0), 1.0),
            )
        )
    return findings


def _ref_index(ref: str, prefix: str) -> int | None:
    ref = ref.strip().strip("[]").lower()
    if not ref.startswith(prefix) or not ref[len(prefix) :].isdigit():
        return None
    return int(ref[len(prefix) :])


# --- agent ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class CategoryAgent:
    deps: AgentDeps
    category: Category

    def __call__(self, state: AgentState) -> NodeResult:
        config = state.configs.get(self.category) or clamp_config(self.category, None)
        query = (state.rewritten_query or state.query)[:MAX_QUERY_CHARS]
        filters = category_filters(state.filters, self.category)

        chunks = self._retrieve(query, filters, config, state.user)
        graph = GraphEvidence()
        if state.question_shape in ("relational", "mixed"):
            graph = self._graph_evidence(state.relational_intents, filters, state.user)
            if graph.doc_ids:
                chunks = self._join_graph_docs(query, filters, config, state.user, chunks, graph)

        findings = self._extract(state, config, chunks, graph.facts)
        return NodeResult(
            update={
                "findings": {self.category: findings},
                "evidence": {self.category: chunks},
            },
            summary=(
                f"{len(chunks)} chunk(s), {len(graph.calls)} graph call(s), "
                f"{len(findings)} finding(s)"
            ),
            output={
                "chunk_ids": [c.chunk_id for c in chunks],
                "graph_calls": graph.calls,
                "findings": len(findings),
            },
            hyperparams=config.model_dump(mode="json"),
        )

    def _retrieve(
        self, query: str, filters: SearchFilters, config: CategoryConfig, ctx: AccessContext
    ) -> list[ChunkRef]:
        request = SearchRequest(
            query=query,
            mode="hybrid",
            filters=filters,
            k=config.k,
            graph_expand=config.graph_expand,
        )
        return [to_chunk_ref(hit) for hit in self.deps.retrieve_chunks(request, ctx).hits]

    def _join_graph_docs(
        self,
        query: str,
        filters: SearchFilters,
        config: CategoryConfig,
        ctx: AccessContext,
        chunks: list[ChunkRef],
        graph: GraphEvidence,
    ) -> list[ChunkRef]:
        doc_ids = list(dict.fromkeys(graph.doc_ids))
        if filters.doc_ids:  # never widen a user doc restriction
            doc_ids = [d for d in doc_ids if d in filters.doc_ids]
        if not doc_ids:
            return chunks
        linked = self._retrieve(query, filters.model_copy(update={"doc_ids": doc_ids}), config, ctx)
        seen = {c.chunk_id for c in chunks}
        return chunks + [c for c in linked if c.chunk_id not in seen]

    def _graph_evidence(
        self, intents: list[RelationalIntent], filters: SearchFilters, ctx: AccessContext
    ) -> GraphEvidence:
        evidence = GraphEvidence()
        for intent in plan_graph_calls(intents, filters):
            try:
                self._call_tool(intent, filters, ctx, evidence)
            except (RetrievalError, ValueError) as error:
                log.warning("agent_graph_call_failed", intent=intent, error=str(error))
            evidence.calls.append(intent)
        return evidence

    def _call_tool(
        self,
        intent: RelationalIntent,
        filters: SearchFilters,
        ctx: AccessContext,
        evidence: GraphEvidence,
    ) -> None:
        if intent == "decisions":
            start, end = date_range(filters)
            for decision in self.deps.list_decisions(
                ctx,
                entities=filters.entities or None,
                date_from=start,
                date_to=end,
                containers=filters.containers or None,
            ):
                when = f" on {decision.decided_at:%Y-%m-%d}" if decision.decided_at else ""
                who = f" by {decision.decided_by}" if decision.decided_by else ""
                evidence.facts.append(
                    f"Decision{when}{who} in '{decision.doc_title}': {decision.text}"
                )
                evidence.doc_ids.append(decision.doc_id)
        elif intent == "action_items":
            start, end = date_range(filters, DateKind.DUE, DateKind.DEADLINE)
            for item in self.deps.list_action_items(
                ctx,
                owner=action_item_owner(filters),
                due_from=start,
                due_to=end,
                entities=filters.entities or None,
            ):
                due = f", due {item.due.isoformat()}" if item.due else ""
                owner = f" (owner {item.owner_name})" if item.owner_name else ""
                evidence.facts.append(
                    f"Action item{owner}{due}, {item.status}, from '{item.doc_title}': {item.text}"
                )
                evidence.doc_ids.append(item.doc_id)
        else:
            template, params = self._template_call(intent, filters)
            result = self.deps.graph_query(template, params, ctx)
            evidence.facts.extend(f"Path: {p.path}" for p in result.paths)
            evidence.facts.extend(_row_fact(template, row) for row in result.rows)
            evidence.doc_ids.extend(result.doc_ids)

    @staticmethod
    def _template_call(
        intent: RelationalIntent, filters: SearchFilters
    ) -> tuple[TemplateId, dict[str, Any]]:
        if intent == "related" and filters.related is not None:
            related = filters.related
            params: dict[str, Any] = {"doc_id": related.doc_id, "hops": related.hops}
            if related.link_types:
                params["link_types"] = [str(t) for t in related.link_types]
            return "related_docs", params
        if intent == "people" and filters.entities:
            return "people_for", {"entity_id": filters.entities[0]}
        if intent == "people" and filters.related is not None:
            return "people_for", {"doc_id": filters.related.doc_id}
        if intent == "timeline" and filters.entities:
            return "timeline", {"entity_id": filters.entities[0]}
        raise ValueError(f"no parameters for graph intent {intent!r}")

    def _extract(
        self, state: AgentState, config: CategoryConfig, chunks: list[ChunkRef], facts: list[str]
    ) -> list[Finding]:
        if not chunks and not facts:
            return []
        prompt = (
            f"Question:\n{state.rewritten_query or state.query}\n\n"
            f"Evidence:\n{render_evidence(chunks, facts)}"
        )
        if state.review_instruction:
            prompt += f"\n\nReviewer instruction:\n{state.review_instruction}"
        result = self.deps.llm.complete(
            [
                Message(
                    role="system",
                    content=EXTRACT_SYSTEM.format(
                        category=self.category, style=config.answer_style
                    ),
                ),
                Message(role="user", content=prompt),
            ],
            tier="smart",
            temperature=config.temperature,
            max_tokens=EXTRACT_MAX_TOKENS,
            response_model=ExtractedFindings,
        )
        return to_findings(result.parsed, self.category, chunks, facts)


def _row_fact(template: TemplateId, row: dict[str, Any]) -> str:
    rendered = ", ".join(f"{key}={value}" for key, value in sorted(row.items()))
    return f"{template}: {rendered}"
