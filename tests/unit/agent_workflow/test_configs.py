"""T7.4: per-category hyperparameter bounds, clamping and the config agent."""

from collections.abc import Callable

import pytest

from knowledge_assistant.agent_workflow.configs import (
    CATEGORY_BOUNDS,
    ConfigProposal,
    ConfigProposals,
    SelectConfigsNode,
    clamp_config,
)
from knowledge_assistant.agent_workflow.deps import AgentDeps
from knowledge_assistant.agent_workflow.models import CategoryConfig
from knowledge_assistant.agent_workflow.state import AgentState
from knowledge_assistant.identity import AccessContext
from knowledge_assistant.platform import FakeLLM
from knowledge_assistant.retrieval import Category


@pytest.mark.parametrize(
    ("category", "temperature", "k", "threshold", "graph_expand"),
    [
        (Category.COLLABORATION, 0.4, 12, 0.0, True),
        (Category.ENTERPRISE, 0.0, 6, 0.3, False),
        (Category.KNOWLEDGE, 0.2, 8, 0.15, True),
    ],
)
def test_defaults_match_the_spec_table(
    category: Category, temperature: float, k: int, threshold: float, graph_expand: bool
) -> None:
    config = clamp_config(category, None)

    assert (config.temperature, config.k, config.rerank_threshold, config.graph_expand) == (
        temperature,
        k,
        threshold,
        graph_expand,
    )
    assert config.clamped == []


def test_enterprise_temperature_is_always_zero() -> None:
    config = clamp_config(
        Category.ENTERPRISE, ConfigProposal(category=Category.ENTERPRISE, temperature=0.9)
    )

    assert config.temperature == 0.0
    assert config.clamped == ["temperature"]


def test_out_of_bounds_proposals_are_clamped_and_recorded() -> None:
    config = clamp_config(
        Category.COLLABORATION,
        ConfigProposal(
            category=Category.COLLABORATION, temperature=0.05, k=99, rerank_threshold=-1.0
        ),
    )

    assert (config.temperature, config.k, config.rerank_threshold) == (0.2, 16, 0.0)
    assert config.clamped == ["temperature", "k", "rerank_threshold"]


def test_in_bounds_adjustments_are_kept() -> None:
    config = clamp_config(
        Category.KNOWLEDGE,
        ConfigProposal(category=Category.KNOWLEDGE, k=6, temperature=0.1, graph_expand=False),
    )

    assert (config.k, config.temperature, config.graph_expand) == (6, 0.1, False)
    assert config.clamped == []


def test_every_category_has_bounds() -> None:
    assert set(CATEGORY_BOUNDS) == set(Category)


def test_node_clamps_llm_proposals_per_selected_category(
    ctx: AccessContext, make_deps: Callable[..., AgentDeps]
) -> None:
    llm = FakeLLM(
        {
            "Question shape:": ConfigProposals(
                configs=[ConfigProposal(category=Category.ENTERPRISE, k=2, temperature=0.7)]
            )
        }
    )
    state = AgentState(
        thread_id="t",
        user=ctx,
        query="exact notice period",
        categories=[Category.ENTERPRISE, Category.KNOWLEDGE],
    )

    result = SelectConfigsNode(make_deps(llm=llm))(state)

    configs: dict[Category, CategoryConfig] = result.update["configs"]
    assert configs[Category.ENTERPRISE].k == 4
    assert configs[Category.ENTERPRISE].temperature == 0.0
    assert configs[Category.ENTERPRISE].clamped == ["temperature", "k"]
    assert configs[Category.KNOWLEDGE] == clamp_config(Category.KNOWLEDGE, None)
    assert (llm.calls[0].tier, llm.calls[0].temperature) == ("fast", 0.0)


def test_invalid_llm_output_falls_back_to_bounded_defaults(
    ctx: AccessContext, make_deps: Callable[..., AgentDeps]
) -> None:
    llm = FakeLLM({"Question shape:": "not json"})
    state = AgentState(thread_id="t", user=ctx, query="q", categories=[Category.COLLABORATION])

    result = SelectConfigsNode(make_deps(llm=llm))(state)

    assert result.update["configs"] == {
        Category.COLLABORATION: clamp_config(Category.COLLABORATION, None)
    }
