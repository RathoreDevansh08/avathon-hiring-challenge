"""select_configs: the config agent picks per-category hyperparameters within hard bounds.

The LLM (fast tier, temperature 0) may propose adjustments for the query (e.g. "exact notice
period" → smaller k). Code clamps every proposal to the bounds table from the spec; clamped
fields are listed in `CategoryConfig.clamped` and logged. Enterprise temperature is always 0.
"""

from dataclasses import dataclass

import structlog
from pydantic import BaseModel, Field

from knowledge_assistant.agent_workflow.deps import AgentDeps
from knowledge_assistant.agent_workflow.models import CategoryConfig
from knowledge_assistant.agent_workflow.state import AgentState, NodeResult
from knowledge_assistant.platform import LLMOutputInvalid, Message
from knowledge_assistant.retrieval import Category

log = structlog.get_logger(__name__)

CONFIG_MAX_TOKENS = 400


@dataclass(frozen=True)
class CategoryBounds:
    temperature: tuple[float, float]
    default_temperature: float
    k: tuple[int, int]
    default_k: int
    rerank_threshold: tuple[float, float]
    default_rerank_threshold: float
    default_graph_expand: bool
    answer_style: str


# SPEC-agent-workflow "select_configs" table. Changing these needs approval (Ask first).
CATEGORY_BOUNDS: dict[Category, CategoryBounds] = {
    Category.COLLABORATION: CategoryBounds(
        temperature=(0.2, 0.5),
        default_temperature=0.4,
        k=(8, 16),
        default_k=12,
        rerank_threshold=(0.0, 0.1),
        default_rerank_threshold=0.0,
        default_graph_expand=True,
        answer_style="gist; who said what, when",
    ),
    Category.ENTERPRISE: CategoryBounds(
        temperature=(0.0, 0.0),
        default_temperature=0.0,
        k=(4, 8),
        default_k=6,
        rerank_threshold=(0.3, 1.0),
        default_rerank_threshold=0.3,
        default_graph_expand=False,
        answer_style="precise; quote clauses verbatim; cite every sentence",
    ),
    Category.KNOWLEDGE: CategoryBounds(
        temperature=(0.0, 0.3),
        default_temperature=0.2,
        k=(6, 12),
        default_k=8,
        rerank_threshold=(0.1, 0.2),
        default_rerank_threshold=0.15,
        default_graph_expand=True,
        answer_style="technical; include paths, links and snippets",
    ),
}

CONFIG_SYSTEM = (
    "You tune retrieval settings for specialist search agents of an enterprise knowledge "
    "assistant. For each listed category you may adjust: temperature (answer creativity), k "
    "(number of passages to retrieve), rerank_threshold (minimum relevance to keep a passage) "
    "and graph_expand (follow links between documents). Allowed ranges and defaults:\n"
    "{bounds}\n"
    "Use smaller k for narrow, exact questions and larger k for broad overviews. Omit a field "
    "to keep its default. Reply only with JSON matching the schema."
)


class ConfigProposal(BaseModel):
    category: Category
    temperature: float | None = None
    k: int | None = None
    rerank_threshold: float | None = None
    graph_expand: bool | None = None


class ConfigProposals(BaseModel):
    configs: list[ConfigProposal] = Field(default_factory=list)


def _clamp[N: (int, float)](value: N, bounds: tuple[N, N]) -> N:
    low, high = bounds
    return min(max(value, low), high)


def clamp_config(category: Category, proposal: ConfigProposal | None) -> CategoryConfig:
    """Apply the bounds table; out-of-bounds proposals are clamped and listed in `clamped`."""
    bounds = CATEGORY_BOUNDS[category]
    proposal = proposal or ConfigProposal(category=category)
    clamped: list[str] = []

    temperature = bounds.default_temperature
    if proposal.temperature is not None:
        temperature = _clamp(proposal.temperature, bounds.temperature)
        if temperature != proposal.temperature:
            clamped.append("temperature")
    k = bounds.default_k
    if proposal.k is not None:
        k = _clamp(proposal.k, bounds.k)
        if k != proposal.k:
            clamped.append("k")
    threshold = bounds.default_rerank_threshold
    if proposal.rerank_threshold is not None:
        threshold = _clamp(proposal.rerank_threshold, bounds.rerank_threshold)
        if threshold != proposal.rerank_threshold:
            clamped.append("rerank_threshold")
    graph_expand = bounds.default_graph_expand
    if proposal.graph_expand is not None:
        graph_expand = proposal.graph_expand

    if clamped:
        log.info(
            "agent_config_clamped",
            category=str(category),
            fields=clamped,
            proposal=proposal.model_dump(mode="json", exclude_none=True),
        )
    return CategoryConfig(
        category=category,
        temperature=temperature,
        k=k,
        rerank_threshold=threshold,
        graph_expand=graph_expand,
        answer_style=bounds.answer_style,
        clamped=clamped,
    )


def describe_bounds(categories: list[Category]) -> str:
    lines = []
    for category in categories:
        b = CATEGORY_BOUNDS[category]
        lines.append(
            f"- {category}: temperature {b.temperature[0]}–{b.temperature[1]} "
            f"(default {b.default_temperature}), k {b.k[0]}–{b.k[1]} (default {b.default_k}), "
            f"rerank_threshold {b.rerank_threshold[0]}–{b.rerank_threshold[1]} "
            f"(default {b.default_rerank_threshold}), graph_expand default "
            f"{str(b.default_graph_expand).lower()}"
        )
    return "\n".join(lines)


def propose(deps: AgentDeps, state: AgentState, categories: list[Category]) -> ConfigProposals:
    prompt = (
        f"Question:\n{state.rewritten_query or state.query}\n"
        f"Question shape: {state.question_shape or 'lookup'}\n"
        f"Categories: {', '.join(map(str, categories))}"
    )
    if state.review_instruction:
        prompt += f"\nReviewer instruction:\n{state.review_instruction}"
    try:
        result = deps.llm.complete(
            [
                Message(
                    role="system", content=CONFIG_SYSTEM.format(bounds=describe_bounds(categories))
                ),
                Message(role="user", content=prompt),
            ],
            tier="fast",
            temperature=0.0,
            max_tokens=CONFIG_MAX_TOKENS,
            response_model=ConfigProposals,
        )
    except LLMOutputInvalid:
        # Tuning is optional: the bounded defaults are always a valid configuration.
        log.warning("agent_config_proposal_invalid", categories=[str(c) for c in categories])
        return ConfigProposals()
    return result.parsed


def select_configs(proposals: ConfigProposals, categories: list[Category]) -> list[CategoryConfig]:
    by_category = {p.category: p for p in proposals.configs}
    return [clamp_config(c, by_category.get(c)) for c in categories]


@dataclass(frozen=True)
class SelectConfigsNode:
    deps: AgentDeps

    def __call__(self, state: AgentState) -> NodeResult:
        categories = list(dict.fromkeys(state.categories)) or list(Category)
        configs = select_configs(propose(self.deps, state, categories), categories)
        clamped = {str(c.category): c.clamped for c in configs if c.clamped}
        summary = ", ".join(f"{c.category}: k={c.k}, t={c.temperature}" for c in configs)
        if clamped:
            summary += f" (clamped {sum(len(v) for v in clamped.values())} value(s))"
        return NodeResult(
            update={"categories": categories, "configs": {c.category: c for c in configs}},
            summary=summary,
            output={"configs": [c.model_dump(mode="json") for c in configs]},
            hyperparams={"tier": "fast", "temperature": 0.0, "clamped": clamped},
        )
