"""Fail if the latest stored evaluation run regresses below the SPEC-evaluation targets.

Run after `python -m knowledge_assistant.evaluation run` against the full ingested stack:
    uv run pytest -m eval tests/eval/test_thresholds.py
"""

import pytest

from knowledge_assistant.evaluation import RunSummary, latest_run
from knowledge_assistant.evaluation.targets import TARGETS, Target, target_variant

pytestmark = pytest.mark.eval


@pytest.fixture(scope="module")
def run() -> RunSummary:
    stored = latest_run()
    assert stored is not None, "no evaluation run stored; run the evaluation CLI first"
    return stored


def test_run_is_reproducible(run: RunSummary) -> None:
    assert run.git_sha != "unknown"
    assert run.corpus_hash not in ("missing", "")
    assert run.judge_prompt_version != "none", "LLM-judged metrics are required"


@pytest.mark.parametrize("target", TARGETS, ids=lambda t: t.metric)
def test_target_met(run: RunSummary, target: Target) -> None:
    variant = target_variant(list(run.metrics))
    value = run.metrics[variant].get(target.metric)

    assert target.met(value), f"{target.metric} on {variant} = {value} (target {target.describe()})"
