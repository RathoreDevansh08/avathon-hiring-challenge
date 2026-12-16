"""LLM judge: prompt loading, structured verdicts and score normalization (FakeLLM)."""

from pathlib import Path

import pytest

from knowledge_assistant.agent_workflow import Citation
from knowledge_assistant.evaluation.judge import (
    ClaimVerdict,
    FactVerdict,
    FaithfulnessVerdict,
    Judge,
    JudgeError,
    KeyFactVerdict,
    RelevanceVerdict,
    load_prompts,
)
from knowledge_assistant.platform import FakeLLM

REPO_ROOT = Path(__file__).resolve().parents[3]


def _write_prompts(root: Path, version: str = "judge-test") -> Path:
    (root / "VERSION").write_text(version + "\n", encoding="utf-8")
    (root / "faithfulness.md").write_text("FAITH $question | $answer | $sources", encoding="utf-8")
    (root / "answer_relevance.md").write_text("RELEVANCE $question | $answer", encoding="utf-8")
    (root / "key_facts.md").write_text("KEYFACTS $answer | $facts", encoding="utf-8")
    return root


def _citation(n: int, doc_id: str) -> Citation:
    return Citation(n=n, doc_id=doc_id, chunk_id=f"{doc_id}#0", title="Doc", quote="q")


def test_committed_prompts_load_with_a_version() -> None:
    prompts = load_prompts(REPO_ROOT / "eval" / "judge")

    assert prompts.version == "judge-v1"


def test_missing_prompt_dir_raises_judge_error(tmp_path: Path) -> None:
    with pytest.raises(JudgeError):
        load_prompts(tmp_path / "nope")


def test_faithfulness_is_supported_over_total_claims(tmp_path: Path) -> None:
    verdict = FaithfulnessVerdict(
        claims=[
            ClaimVerdict(claim="a", supported=True),
            ClaimVerdict(claim="b", supported=True),
            ClaimVerdict(claim="c", supported=False),
            ClaimVerdict(claim="d", supported=True),
        ]
    )
    llm = FakeLLM(responses={"FAITH": verdict})
    judge = Judge(llm, load_prompts(_write_prompts(tmp_path)), model_label="fake")

    score = judge.faithfulness("q?", "answer", [_citation(1, "ENT-CON-003")])

    assert score == pytest.approx(0.75)
    call = llm.calls[0]
    assert call.tier == "smart"
    assert call.temperature == 0
    assert call.json_schema is not None
    assert "ENT-CON-003" in call.messages[-1].content


def test_faithfulness_without_claims_is_undefined(tmp_path: Path) -> None:
    llm = FakeLLM(responses={"FAITH": FaithfulnessVerdict(claims=[])})
    judge = Judge(llm, load_prompts(_write_prompts(tmp_path)), model_label="fake")

    assert judge.faithfulness("q?", "I could not find that.", []) is None


@pytest.mark.parametrize(("score", "expected"), [(1, 0.0), (3, 0.5), (4, 0.75), (5, 1.0)])
def test_answer_relevance_normalizes_rubric(tmp_path: Path, score: int, expected: float) -> None:
    llm = FakeLLM(responses={"RELEVANCE": RelevanceVerdict(score=score)})
    judge = Judge(llm, load_prompts(_write_prompts(tmp_path)), model_label="fake")

    assert judge.answer_relevance("q?", "a") == pytest.approx(expected)


def test_key_facts_present_matches_by_normalized_fact(tmp_path: Path) -> None:
    verdict = KeyFactVerdict(
        facts=[FactVerdict(fact="90 Days.", present=True), FactVerdict(fact="x", present=False)]
    )
    llm = FakeLLM(responses={"KEYFACTS": verdict})
    judge = Judge(llm, load_prompts(_write_prompts(tmp_path)), model_label="fake")

    found = judge.key_facts_present("three months", ["90 days", "written notice"])

    assert found == {"90 days": True, "written notice": False}


def test_key_facts_present_with_no_facts_makes_no_call(tmp_path: Path) -> None:
    llm = FakeLLM()
    judge = Judge(llm, load_prompts(_write_prompts(tmp_path)), model_label="fake")

    assert judge.key_facts_present("a", []) == {}
    assert llm.calls == []


def test_judge_exposes_prompt_version_and_model_label(tmp_path: Path) -> None:
    judge = Judge(FakeLLM(), load_prompts(_write_prompts(tmp_path, "v9")), model_label="m")

    assert judge.prompt_version == "v9"
    assert judge.model_label == "m"
