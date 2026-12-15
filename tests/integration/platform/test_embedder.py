"""Real bge-small model (downloaded from Hugging Face on first run, then cached)."""

import math
from collections.abc import Sequence

import pytest

from knowledge_assistant.platform.models import SentenceTransformerEmbedder

pytestmark = pytest.mark.integration

MODEL = "BAAI/bge-small-en-v1.5"


@pytest.fixture(scope="module")
def embedder() -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(MODEL, dim=384)


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))  # vectors are unit-normalized


def test_returns_384_dim_unit_vectors(embedder: SentenceTransformerEmbedder) -> None:
    vectors = embedder.embed(
        ["The contract renews every year.", "Grid outage report"], kind="passage"
    )

    assert [len(v) for v in vectors] == [384, 384]
    assert all(math.isclose(math.sqrt(sum(x * x for x in v)), 1.0, rel_tol=1e-4) for v in vectors)


def test_query_is_closer_to_a_paraphrase_than_to_an_unrelated_passage(
    embedder: SentenceTransformerEmbedder,
) -> None:
    (query,) = embedder.embed(
        ["How much notice is needed to end the vendor agreement?"], kind="query"
    )
    paraphrase, unrelated = embedder.embed(
        [
            "Either party may terminate this supplier contract with 90 days written notice.",
            "The team lunch is scheduled for Friday at noon in the cafeteria.",
        ],
        kind="passage",
    )

    assert _cosine(query, paraphrase) > _cosine(query, unrelated) + 0.1
