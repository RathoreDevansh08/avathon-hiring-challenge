import math
from collections.abc import Sequence

import pytest

from knowledge_assistant.platform import FakeEmbedder, get_embedder, get_settings
from knowledge_assistant.platform.models import (
    BGE_QUERY_INSTRUCTION,
    SentenceTransformerEmbedder,
    UnknownEmbedderError,
)


def _norm(vector: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in vector))


def test_fake_embedder_returns_unit_vectors_of_the_configured_dim() -> None:
    (vector,) = FakeEmbedder(dim=384).embed(["hello"], kind="passage")

    assert len(vector) == 384
    assert _norm(vector) == pytest.approx(1.0)


def test_fake_embedder_is_deterministic_and_text_sensitive() -> None:
    embedder = FakeEmbedder(dim=16)

    first, same, other = embedder.embed(["alpha", "alpha", "beta"], kind="passage")

    assert first == same
    assert first != other


def test_fake_embedder_maps_query_and_passage_of_the_same_text_together() -> None:
    embedder = FakeEmbedder(dim=16)

    assert embedder.embed(["x"], kind="query") == embedder.embed(["x"], kind="passage")


def test_fake_embedder_output_is_pinned_so_it_is_stable_across_processes() -> None:
    # SHA-256 based, never Python's per-process salted hash(): these values must never change,
    # or vectors stored by earlier test runs/fixtures would stop matching.
    (vector,) = FakeEmbedder(dim=4).embed(["stable"], kind="passage")

    assert vector == pytest.approx([0.567735, 0.753084, -0.111809, 0.313114], abs=1e-6)


class _RecordingModel:
    """Stands in for SentenceTransformer: records inputs, returns fixed-size vectors."""

    def __init__(self) -> None:
        self.inputs: list[str] = []

    def encode(
        self, sentences: list[str], *, batch_size: int, normalize_embeddings: bool
    ) -> list[list[float]]:
        assert normalize_embeddings
        self.inputs.extend(sentences)
        return [[1.0, 0.0, 0.0] for _ in sentences]


def test_bge_query_instruction_is_prepended_to_queries_only() -> None:
    model = _RecordingModel()
    embedder = SentenceTransformerEmbedder("bge", dim=3, load_model=lambda _name: model)

    embedder.embed(["find contracts"], kind="query")
    embedder.embed(["a contract clause"], kind="passage")

    assert model.inputs == [BGE_QUERY_INSTRUCTION + "find contracts", "a contract clause"]


def test_sentence_transformer_model_loads_lazily_and_once() -> None:
    loads: list[str] = []

    def load(name: str) -> _RecordingModel:
        loads.append(name)
        return _RecordingModel()

    embedder = SentenceTransformerEmbedder("BAAI/bge-small-en-v1.5", dim=3, load_model=load)
    assert loads == []

    embedder.embed(["a"], kind="passage")
    embedder.embed(["b"], kind="passage")

    assert loads == ["BAAI/bge-small-en-v1.5"]


def test_get_embedder_selects_by_embedding_provider_and_is_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NEO4J_PASSWORD", "unused")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "fake")
    monkeypatch.setenv("EMBEDDING_DIM", "32")
    get_settings.cache_clear()
    get_embedder.cache_clear()
    try:
        embedder = get_embedder()

        assert isinstance(embedder, FakeEmbedder)
        assert embedder.dim == 32
        assert get_embedder() is embedder
    finally:
        get_embedder.cache_clear()
        get_settings.cache_clear()


def test_unknown_embedding_provider_lists_the_valid_ones(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEO4J_PASSWORD", "unused")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "nope")
    get_settings.cache_clear()
    get_embedder.cache_clear()
    try:
        with pytest.raises(UnknownEmbedderError, match=r"'nope'.*fake.*sentence-transformers"):
            get_embedder()
    finally:
        get_embedder.cache_clear()
        get_settings.cache_clear()
