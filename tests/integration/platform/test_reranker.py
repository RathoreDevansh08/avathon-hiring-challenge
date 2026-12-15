"""Real cross-encoder (downloaded from Hugging Face on first run, then cached)."""

import pytest

from knowledge_assistant.platform.models import CrossEncoderReranker

pytestmark = pytest.mark.integration

CASES = [
    (
        "How much notice is required to terminate the maintenance contract?",
        "Either party may terminate this maintenance agreement with 90 days written notice.",
        ["The canteen menu changes every Monday.", "Inverter firmware 2.3 fixes a voltage bug."],
    ),
    (
        "Which firmware version fixed the inverter voltage bug?",
        "Release 2.3 of the inverter firmware resolves the over-voltage trip issue.",
        ["Quarterly revenue grew by 4 percent.", "Please book meeting rooms a day ahead."],
    ),
    (
        "Who approved the outage handling SOP?",
        "The outage handling SOP v2 was approved by Priya Nair on 3 March.",
        ["The README explains how to run the tests.", "Lunch is provided on Fridays."],
    ),
]


@pytest.fixture(scope="module")
def reranker() -> CrossEncoderReranker:
    return CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")


@pytest.mark.parametrize(("query", "relevant", "distractors"), CASES)
def test_relevant_passage_ranks_first(
    reranker: CrossEncoderReranker, query: str, relevant: str, distractors: list[str]
) -> None:
    scores = reranker.score(query, [*distractors, relevant])

    assert scores.index(max(scores)) == len(distractors)
