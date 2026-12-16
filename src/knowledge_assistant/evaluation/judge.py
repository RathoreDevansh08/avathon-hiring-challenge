"""LLM-as-judge for faithfulness, answer relevance and key-fact fallback (SPEC-evaluation).

Prompts are fixed, versioned files in `eval/judge/` (the version lives in `eval/judge/VERSION`
and is stored with every run). Calls use the smart tier at temperature 0 with structured output.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from string import Template

from pydantic import BaseModel, Field

from knowledge_assistant.agent_workflow import Citation
from knowledge_assistant.evaluation import metrics
from knowledge_assistant.platform import LLMClient, Message

DEFAULT_PROMPT_DIR = Path("eval/judge")
PROMPT_FILES = ("faithfulness", "answer_relevance", "key_facts")
JUDGE_TEMPERATURE = 0.0
JUDGE_MAX_TOKENS = 1500
SYSTEM_PROMPT = "You are an impartial evaluation judge. Reply with JSON only."


class JudgeError(Exception):
    """Judge prompts are missing or malformed."""


class ClaimVerdict(BaseModel):
    claim: str
    supported: bool
    source_numbers: list[int] = Field(default_factory=list)


class FaithfulnessVerdict(BaseModel):
    claims: list[ClaimVerdict] = Field(default_factory=list)


class RelevanceVerdict(BaseModel):
    score: int = Field(ge=1, le=5)
    rationale: str = ""


class FactVerdict(BaseModel):
    fact: str
    present: bool


class KeyFactVerdict(BaseModel):
    facts: list[FactVerdict] = Field(default_factory=list)


@dataclass(frozen=True)
class JudgePrompts:
    version: str
    faithfulness: Template
    answer_relevance: Template
    key_facts: Template


def load_prompts(prompt_dir: Path = DEFAULT_PROMPT_DIR) -> JudgePrompts:
    """Read the versioned judge prompts; raises `JudgeError` if any file is missing."""
    try:
        version = (prompt_dir / "VERSION").read_text(encoding="utf-8").strip()
        texts = {
            name: (prompt_dir / f"{name}.md").read_text(encoding="utf-8") for name in PROMPT_FILES
        }
    except OSError as exc:
        raise JudgeError(f"judge prompts not readable in {prompt_dir}: {exc}") from exc
    if not version:
        raise JudgeError(f"{prompt_dir / 'VERSION'} is empty")
    return JudgePrompts(
        version=version,
        faithfulness=Template(texts["faithfulness"]),
        answer_relevance=Template(texts["answer_relevance"]),
        key_facts=Template(texts["key_facts"]),
    )


def format_sources(citations: Sequence[Citation]) -> str:
    """Render citations as numbered source blocks for the faithfulness prompt."""
    if not citations:
        return "(no sources cited)"
    return "\n\n".join(
        f"[{citation.n}] {citation.title} ({citation.doc_id})\n{citation.quote}"
        for citation in citations
    )


class Judge:
    """Scores answers with an (instrumented) `LLMClient`; `model_label` is recorded per run."""

    def __init__(self, llm: LLMClient, prompts: JudgePrompts, *, model_label: str) -> None:
        self._llm = llm
        self._prompts = prompts
        self.model_label = model_label

    @property
    def prompt_version(self) -> str:
        return self._prompts.version

    def _ask[M: BaseModel](self, prompt: str, response_model: type[M]) -> M:
        result = self._llm.complete(
            [Message(role="system", content=SYSTEM_PROMPT), Message(role="user", content=prompt)],
            tier="smart",
            temperature=JUDGE_TEMPERATURE,
            max_tokens=JUDGE_MAX_TOKENS,
            response_model=response_model,
        )
        return result.parsed

    def faithfulness(
        self, question: str, answer: str, citations: Sequence[Citation]
    ) -> float | None:
        """Supported claims / total claims, judged against the cited chunks' quotes."""
        prompt = self._prompts.faithfulness.safe_substitute(
            question=question, answer=answer, sources=format_sources(citations)
        )
        verdict = self._ask(prompt, FaithfulnessVerdict)
        return metrics.faithfulness([claim.supported for claim in verdict.claims])

    def answer_relevance(self, question: str, answer: str) -> float:
        """Judge 1–5 rubric score normalized to 0–1."""
        prompt = self._prompts.answer_relevance.safe_substitute(question=question, answer=answer)
        return metrics.normalize_relevance(self._ask(prompt, RelevanceVerdict).score)

    def key_facts_present(self, answer: str, facts: Sequence[str]) -> dict[str, bool]:
        """Judge fallback for key facts the string match missed; unknown facts → False."""
        if not facts:
            return {}
        listed = "\n".join(f"- {fact}" for fact in facts)
        prompt = self._prompts.key_facts.safe_substitute(answer=answer, facts=listed)
        verdict = self._ask(prompt, KeyFactVerdict)
        judged = {metrics.normalize_text(v.fact): v.present for v in verdict.facts}
        return {fact: judged.get(metrics.normalize_text(fact), False) for fact in facts}
