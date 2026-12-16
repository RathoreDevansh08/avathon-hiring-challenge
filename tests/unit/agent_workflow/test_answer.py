"""T7.6: merge_rerank, cited synthesize, verify with at most one revision."""

from collections.abc import Callable

from knowledge_assistant.agent_workflow.answer import (
    FAITHFULNESS_THRESHOLD,
    NOT_FOUND_ANSWER,
    TOP_N,
    ClaimCheck,
    MergeRerankNode,
    SynthesisOutput,
    SynthesizeNode,
    VerificationOutput,
    VerifyNode,
    build_citations,
    score_faithfulness,
    select_chunks,
    synthesis_temperature,
)
from knowledge_assistant.agent_workflow.configs import clamp_config
from knowledge_assistant.agent_workflow.deps import AgentDeps
from knowledge_assistant.agent_workflow.state import AgentState, ChunkRef, Verification
from knowledge_assistant.identity import AccessContext
from knowledge_assistant.platform import FakeLLM
from knowledge_assistant.retrieval import Category


def _chunk(
    chunk_id: str,
    doc_id: str,
    text: str = "Voltix contract notice period",
    category: Category = Category.ENTERPRISE,
    rerank: float | None = None,
) -> ChunkRef:
    return ChunkRef(
        chunk_id=chunk_id,
        doc_id=doc_id,
        title=f"Title {doc_id}",
        category=category,
        text=text,
        rerank_score=rerank,
    )


def _state(ctx: AccessContext, **update: object) -> AgentState:
    categories = [Category.ENTERPRISE, Category.COLLABORATION]
    base = AgentState(
        thread_id="t",
        user=ctx,
        query="q",
        rewritten_query="Voltix contract notice period",
        categories=categories,
        configs={c: clamp_config(c, None) for c in categories},
    )
    return base.model_copy(update=update)


def test_merge_dedupes_reranks_and_applies_thresholds(
    ctx: AccessContext, make_deps: Callable[..., AgentDeps]
) -> None:
    shared = _chunk("ch-1", "D1")
    state = _state(
        ctx,
        evidence={
            Category.ENTERPRISE: [shared, _chunk("ch-2", "D2", text="unrelated words")],
            Category.COLLABORATION: [
                shared,
                _chunk("ch-3", "D3", text="Voltix", category=Category.COLLABORATION),
            ],
        },
    )

    result = MergeRerankNode(make_deps())(state)

    merged: list[ChunkRef] = result.update["merged_chunks"]
    assert [c.chunk_id for c in result.update["candidate_chunks"]] == ["ch-1", "ch-2", "ch-3"]
    # ch-2 scores 0 < enterprise threshold 0.3; ch-3 passes collaboration's 0.0 threshold
    assert [c.chunk_id for c in merged] == ["ch-1", "ch-3"]
    assert merged[0].rerank_score == 1.0


def test_select_chunks_applies_pins_exclusions_and_top_n() -> None:
    configs = {Category.ENTERPRISE: clamp_config(Category.ENTERPRISE, None)}
    candidates = [_chunk(f"ch-{i}", f"D{i}", rerank=0.5 + i / 100) for i in range(20)]
    candidates.append(_chunk("low", "PIN", rerank=0.0))

    selected = select_chunks(candidates, configs, pinned_doc_ids=["PIN"], excluded_doc_ids=["D19"])

    assert selected[0].chunk_id == "low"  # pinned despite the threshold
    assert "ch-19" not in {c.chunk_id for c in selected}
    assert len(selected) == TOP_N


def test_synthesis_temperature_is_the_minimum_of_used_categories(ctx: AccessContext) -> None:
    assert synthesis_temperature(_state(ctx)) == 0.0
    collaboration_only = _state(
        ctx,
        categories=[Category.COLLABORATION, Category.KNOWLEDGE],
        configs={c: clamp_config(c, None) for c in Category},
    )
    assert synthesis_temperature(collaboration_only) == 0.2


def test_synthesize_maps_markers_to_citations(
    ctx: AccessContext, make_deps: Callable[..., AgentDeps]
) -> None:
    llm = FakeLLM(
        {"Sources:\n": SynthesisOutput(answer="It is 90 days [1]. Renewal yearly [2, 9].")}
    )
    state = _state(ctx, merged_chunks=[_chunk("ch-1", "D1"), _chunk("ch-2", "D2")])

    result = SynthesizeNode(make_deps(llm=llm))(state)

    assert [(c.n, c.chunk_id) for c in result.update["citations"]] == [(1, "ch-1"), (2, "ch-2")]
    assert (llm.calls[0].tier, llm.calls[0].temperature) == ("smart", 0.0)


def test_synthesize_without_context_says_not_found_without_llm(
    ctx: AccessContext, make_deps: Callable[..., AgentDeps]
) -> None:
    llm = FakeLLM()

    result = SynthesizeNode(make_deps(llm=llm))(_state(ctx))

    assert result.update["draft_answer"] == NOT_FOUND_ANSWER
    assert result.update["citations"] == []
    assert llm.calls == []


def test_synthesize_insufficient_context_says_not_found(
    ctx: AccessContext, make_deps: Callable[..., AgentDeps]
) -> None:
    llm = FakeLLM({"Sources:\n": SynthesisOutput(answer="guess", sufficient=False)})
    state = _state(ctx, merged_chunks=[_chunk("ch-1", "D1")])

    result = SynthesizeNode(make_deps(llm=llm))(state)

    assert result.update["draft_answer"] == NOT_FOUND_ANSWER


def test_build_citations_ignores_out_of_range_markers() -> None:
    assert build_citations("x [3]", [_chunk("ch-1", "D1")]) == []


def test_faithfulness_counts_unsupported_uncited_and_invalid_citations() -> None:
    claims = [
        ClaimCheck(claim="a", cited=[1], supported=True),
        ClaimCheck(claim="b", cited=[1], supported=False),
        ClaimCheck(claim="c", cited=[], supported=True),
    ]

    verification = score_faithfulness(claims, valid_numbers={1}, answer_numbers=[1, 7])

    assert verification.faithfulness == 0.25
    assert verification.unsupported_claims == [
        "b",
        "c",
        "Citation [7] does not match any source",
    ]


def test_verify_triggers_one_revision_below_threshold(
    ctx: AccessContext, make_deps: Callable[..., AgentDeps]
) -> None:
    llm = FakeLLM(
        {
            "Answer to check": VerificationOutput(
                claims=[ClaimCheck(claim="It is 30 days.", cited=[1], supported=False)]
            )
        }
    )
    state = _state(ctx, draft_answer="It is 30 days [1].", merged_chunks=[_chunk("ch-1", "D1")])
    node = VerifyNode(make_deps(llm=llm))

    first = node(state)
    second = node(state.model_copy(update={"revision_count": 1}))

    assert first.goto == "synthesize"
    assert first.update["revision_count"] == 1
    assert first.update["verification"].faithfulness < FAITHFULNESS_THRESHOLD
    assert second.goto == "review_answer"  # max one revision; flagged, not looped
    assert (llm.calls[0].tier, llm.calls[0].temperature) == ("fast", 0.0)


def test_verify_accepts_not_found_answers_without_llm(
    ctx: AccessContext, make_deps: Callable[..., AgentDeps]
) -> None:
    llm = FakeLLM()

    result = VerifyNode(make_deps(llm=llm))(_state(ctx, draft_answer=NOT_FOUND_ANSWER))

    assert result.update["verification"] == Verification(faithfulness=1.0)
    assert result.goto == "review_answer"
    assert llm.calls == []
