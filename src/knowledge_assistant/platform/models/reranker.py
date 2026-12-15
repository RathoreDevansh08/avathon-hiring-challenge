"""Passage rerankers: a deterministic token-overlap fake and a local cross-encoder."""

import re
import threading
from collections.abc import Callable, Sequence
from typing import Any, Protocol

BATCH_SIZE = 32
_TOKEN = re.compile(r"\w+")


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """One relevance score per passage, higher is better (scale is model-specific)."""
        ...


class FakeReranker:
    """Fraction of query tokens present in the passage. Deterministic, no model."""

    name = "fake"

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        query_tokens = set(_TOKEN.findall(query.lower()))
        if not query_tokens:
            return [0.0 for _ in passages]
        return [
            len(query_tokens & set(_TOKEN.findall(passage.lower()))) / len(query_tokens)
            for passage in passages
        ]


class PairScorer(Protocol):
    # Positional-only for the same reason as EncoderModel: the library renamed this parameter.
    def predict(self, pairs: list[tuple[str, str]], /, *, batch_size: int) -> Any: ...


def _load_cross_encoder(name: str) -> PairScorer:
    from sentence_transformers import CrossEncoder  # heavy import: only when needed

    model: PairScorer = CrossEncoder(name, device="cpu")
    return model


class CrossEncoderReranker:
    """Local cross-encoder, loaded lazily once (thread-safe)."""

    def __init__(
        self, model_name: str, *, load_model: Callable[[str], PairScorer] = _load_cross_encoder
    ) -> None:
        self.name = model_name
        self._load_model = load_model
        self._model: PairScorer | None = None
        self._lock = threading.Lock()

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        scores = self._model_instance().predict(
            [(query, passage) for passage in passages], batch_size=BATCH_SIZE
        )
        return [float(s) for s in scores]

    def _model_instance(self) -> PairScorer:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    self._model = self._load_model(self.name)
        return self._model
