"""merge_rerank → synthesize → verify.

- merge_rerank: union the category agents' chunks, dedupe by chunk, rerank with the platform
  reranker against the rewritten query, drop chunks under their category's rerank threshold,
  apply pins/exclusions and keep the top `TOP_N`.
- synthesize (smart tier, temperature = min over the used categories): answer only from the
  merged chunks with `[n]` markers mapped to `Citation`s; "not found in accessible documents"
  when the context is insufficient.
- verify (fast tier): check each claim against its cited chunks. Faithfulness below
  `FAITHFULNESS_THRESHOLD` triggers at most `MAX_REVISIONS` revision(s).
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass

from pydantic import BaseModel, Field

from knowledge_assistant.agent_workflow.configs import clamp_config
from knowledge_assistant.agent_workflow.deps import AgentDeps
from knowledge_assistant.agent_workflow.models import CategoryConfig, Citation, Finding
from knowledge_assistant.agent_workflow.state import (
    AgentState,
    ChunkRef,
    NodeResult,
    Verification,
)
from knowledge_assistant.platform import Message
from knowledge_assistant.retrieval import Category

TOP_N = 12
FAITHFULNESS_THRESHOLD = 0.8
MAX_REVISIONS = 1
QUOTE_CHARS = 300
SOURCE_CHARS = 1500
SYNTHESIZE_MAX_TOKENS = 1500
VERIFY_MAX_TOKENS = 1200
NOT_FOUND_ANSWER = "Not found in accessible documents."
REVIEW_ANSWER_NODE = "review_answer"

_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")

SYNTHESIZE_SYSTEM = (
    "You answer questions for employees using ONLY the numbered sources provided. Rules:\n"
    "- Every sentence that states a fact ends with the source marker(s) it comes from, like "
    "[1] or [2, 3]. Only use numbers of the sources listed.\n"
    "- Do not use outside knowledge and do not guess.\n"
    "- If the sources do not contain enough information to answer, set sufficient to false.\n"
    "- Style: {style}.\n"
    "Reply only with JSON matching the schema."
)
VERIFY_SYSTEM = (
    "You check an answer against its sources. Split the answer into its factual claims. For "
    "each claim list the source numbers it cites and decide whether those cited sources fully "
    "support it. A claim with no citation is not supported. Reply only with JSON matching the "
    "schema."
)


class SynthesisOutput(BaseModel):
    answer: str = Field(default="", max_length=6000)
    sufficient: bool = True


class ClaimCheck(BaseModel):
    claim: str
    cited: list[int] = Field(default_factory=list)
    supported: bool


class VerificationOutput(BaseModel):
    claims: list[ClaimCheck] = Field(default_factory=list)


# --- pure helpers --------------------------------------------------------------------------


def dedupe_chunks(chunk_lists: Iterable[list[ChunkRef]]) -> list[ChunkRef]:
    seen: dict[str, ChunkRef] = {}
    for chunks in chunk_lists:
        for chunk in chunks:
            seen.setdefault(chunk.chunk_id, chunk)
    return list(seen.values())


def select_chunks(
    candidates: list[ChunkRef],
    configs: dict[Category, CategoryConfig],
    *,
    pinned_doc_ids: list[str],
    excluded_doc_ids: list[str],
    top_n: int = TOP_N,
) -> list[ChunkRef]:
    """Exclusions first; pinned docs always kept and ranked first; others must pass their
    category's rerank threshold. Order within each group: rerank score, descending."""
    pinned, excluded = set(pinned_doc_ids), set(excluded_doc_ids)

    def score(chunk: ChunkRef) -> float:
        return chunk.rerank_score if chunk.rerank_score is not None else chunk.score

    def passes(chunk: ChunkRef) -> bool:
        config = configs.get(chunk.category) or clamp_config(chunk.category, None)
        return score(chunk) >= config.rerank_threshold

    kept = [c for c in candidates if c.doc_id not in excluded]
    first = sorted((c for c in kept if c.doc_id in pinned), key=score, reverse=True)
    rest = sorted(
        (c for c in kept if c.doc_id not in pinned and passes(c)), key=score, reverse=True
    )
    return (first + rest)[:top_n]


def synthesis_temperature(state: AgentState) -> float:
    temperatures = [
        (state.configs.get(c) or clamp_config(c, None)).temperature for c in state.categories
    ]
    return min(temperatures, default=0.0)


def cited_numbers(answer: str) -> list[int]:
    numbers: list[int] = []
    for match in _CITATION.finditer(answer):
        numbers += [int(n) for n in match.group(1).split(",")]
    return list(dict.fromkeys(numbers))


def build_citations(answer: str, chunks: list[ChunkRef]) -> list[Citation]:
    """Map `[n]` markers to the n-th merged chunk; out-of-range markers produce no citation."""
    return [
        Citation(
            n=n,
            doc_id=chunks[n - 1].doc_id,
            chunk_id=chunks[n - 1].chunk_id,
            title=chunks[n - 1].title,
            quote=chunks[n - 1].text[:QUOTE_CHARS],
        )
        for n in sorted(cited_numbers(answer))
        if 1 <= n <= len(chunks)
    ]


def score_faithfulness(
    claims: list[ClaimCheck], valid_numbers: set[int], answer_numbers: list[int]
) -> Verification:
    """Share of claims that cite only valid sources and are supported by them.

    Markers in the answer that don't map to a source count as unsupported claims too.
    """
    unsupported = [
        c.claim
        for c in claims
        if not c.supported or not c.cited or not set(c.cited) <= valid_numbers
    ]
    invalid_markers = [n for n in answer_numbers if n not in valid_numbers]
    unsupported += [f"Citation [{n}] does not match any source" for n in invalid_markers]
    total = len(claims) + len(invalid_markers)
    faithfulness = 1.0 if total == 0 else round((total - len(unsupported)) / total, 4)
    return Verification(faithfulness=max(faithfulness, 0.0), unsupported_claims=unsupported)


def render_sources(chunks: list[ChunkRef]) -> str:
    return "\n\n".join(
        f"[{i}] {c.title}{f' / {c.section_path}' if c.section_path else ''}\n"
        f"{c.text[:SOURCE_CHARS]}"
        for i, c in enumerate(chunks, start=1)
    )


def render_findings(findings: list[Finding], chunks: list[ChunkRef]) -> str:
    number = {c.chunk_id: i for i, c in enumerate(chunks, start=1)}
    lines = []
    for finding in findings:
        refs = sorted({number[cid] for cid in finding.chunk_ids if cid in number})
        if refs:
            lines.append(f"- {finding.claim} (sources {', '.join(map(str, refs))})")
    return "\n".join(lines)


def answer_style(state: AgentState) -> str:
    return "; ".join(
        (state.configs.get(c) or clamp_config(c, None)).answer_style for c in state.categories
    )


# --- nodes ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class MergeRerankNode:
    deps: AgentDeps

    def __call__(self, state: AgentState) -> NodeResult:
        candidates = dedupe_chunks(state.evidence.get(c, []) for c in state.categories)
        query = state.rewritten_query or state.query
        scores = self.deps.reranker.score(query, [c.text for c in candidates])
        reranked = [
            c.model_copy(update={"rerank_score": s})
            for c, s in zip(candidates, scores, strict=True)
        ]
        merged = select_chunks(
            reranked,
            state.configs,
            pinned_doc_ids=state.pinned_doc_ids,
            excluded_doc_ids=state.excluded_doc_ids,
        )
        return NodeResult(
            update={
                "candidate_chunks": reranked,
                "merged_chunks": merged,
                "review_instruction": None,
            },
            summary=f"Kept {len(merged)} of {len(reranked)} chunk(s)",
            output={
                "candidates": len(reranked),
                "merged": [{"chunk_id": c.chunk_id, "doc_id": c.doc_id} for c in merged],
            },
            hyperparams={"top_n": TOP_N, "reranker": self.deps.reranker.name},
        )


@dataclass(frozen=True)
class SynthesizeNode:
    deps: AgentDeps

    def __call__(self, state: AgentState) -> NodeResult:
        temperature = synthesis_temperature(state)
        hyperparams = {"tier": "smart", "temperature": temperature, "top_n": TOP_N}
        chunks = state.merged_chunks
        if not chunks:
            return self._result(NOT_FOUND_ANSWER, [], hyperparams, sufficient=False)

        findings = [f for c in state.categories for f in state.findings.get(c, [])]
        prompt = f"Question:\n{state.rewritten_query or state.query}\n\nSources:\n"
        prompt += render_sources(chunks)
        if hints := render_findings(findings, chunks):
            prompt += f"\n\nFindings from specialist agents (verify against the sources):\n{hints}"
        if state.verification and state.verification.unsupported_claims and state.draft_answer:
            prompt += (
                f"\n\nYour previous answer:\n{state.draft_answer}\n"
                "These claims were not supported by their cited sources; fix or remove them:\n"
                + "\n".join(f"- {c}" for c in state.verification.unsupported_claims)
            )
        if state.review_instruction:
            prompt += f"\n\nReviewer instruction:\n{state.review_instruction}"

        result = self.deps.llm.complete(
            [
                Message(role="system", content=SYNTHESIZE_SYSTEM.format(style=answer_style(state))),
                Message(role="user", content=prompt),
            ],
            tier="smart",
            temperature=temperature,
            max_tokens=SYNTHESIZE_MAX_TOKENS,
            response_model=SynthesisOutput,
        )
        output = result.parsed
        if not output.sufficient or not output.answer.strip():
            return self._result(NOT_FOUND_ANSWER, [], hyperparams, sufficient=False)
        answer = output.answer.strip()
        return self._result(answer, build_citations(answer, chunks), hyperparams, sufficient=True)

    @staticmethod
    def _result(
        answer: str, citations: list[Citation], hyperparams: dict[str, object], *, sufficient: bool
    ) -> NodeResult:
        return NodeResult(
            update={"draft_answer": answer, "citations": citations, "review_instruction": None},
            summary=(
                f"Answer with {len(citations)} citation(s)"
                if sufficient
                else "Not enough accessible evidence to answer"
            ),
            output={"sufficient": sufficient, "citations": len(citations)},
            hyperparams=dict(hyperparams),
        )


@dataclass(frozen=True)
class VerifyNode:
    deps: AgentDeps

    def __call__(self, state: AgentState) -> NodeResult:
        answer = state.draft_answer or ""
        if not answer or answer == NOT_FOUND_ANSWER:
            verification = Verification(faithfulness=1.0)
        else:
            verification = self._verify(answer, state.merged_chunks)
        revise = (
            verification.faithfulness < FAITHFULNESS_THRESHOLD
            and state.revision_count < MAX_REVISIONS
        )
        update: dict[str, object] = {"verification": verification}
        if revise:
            update["revision_count"] = state.revision_count + 1
        return NodeResult(
            update=dict(update),
            summary=(
                f"Faithfulness {verification.faithfulness:.2f}" + ("; revising" if revise else "")
            ),
            output={
                "faithfulness": verification.faithfulness,
                "unsupported_claims": len(verification.unsupported_claims),
                "revise": revise,
            },
            hyperparams={"tier": "fast", "temperature": 0.0, "threshold": FAITHFULNESS_THRESHOLD},
            goto="synthesize" if revise else REVIEW_ANSWER_NODE,
        )

    def _verify(self, answer: str, chunks: list[ChunkRef]) -> Verification:
        answer_numbers = cited_numbers(answer)
        valid = {n for n in answer_numbers if 1 <= n <= len(chunks)}
        cited_sources = [(n, chunks[n - 1]) for n in sorted(valid)]
        sources = "\n\n".join(f"[{n}] {c.title}\n{c.text[:SOURCE_CHARS]}" for n, c in cited_sources)
        result = self.deps.llm.complete(
            [
                Message(role="system", content=VERIFY_SYSTEM),
                Message(
                    role="user",
                    content=f"Answer to check:\n{answer}\n\nCited sources:\n{sources or '(none)'}",
                ),
            ],
            tier="fast",
            temperature=0.0,
            max_tokens=VERIFY_MAX_TOKENS,
            response_model=VerificationOutput,
        )
        return score_faithfulness(result.parsed.claims, valid, answer_numbers)
