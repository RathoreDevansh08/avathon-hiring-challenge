"""Text embedders: a deterministic fake for tests and a local sentence-transformers model."""

import hashlib
import math
import threading
from collections.abc import Callable, Sequence
from typing import Any, Literal, Protocol

EmbedKind = Literal["query", "passage"]

# bge models are trained with this instruction on the query side only.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
BATCH_SIZE = 64


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: Sequence[str], *, kind: EmbedKind) -> list[list[float]]: ...


class FakeEmbedder:
    """Deterministic unit vectors derived from SHA-256 of the text (stable across processes).

    `kind` is ignored, so a query and a passage with identical text get identical vectors.
    """

    name = "fake"

    def __init__(self, dim: int) -> None:
        self.dim = dim

    def embed(self, texts: Sequence[str], *, kind: EmbedKind) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        seed = hashlib.sha256(text.encode("utf-8")).digest()
        raw = [
            int.from_bytes(hashlib.sha256(seed + i.to_bytes(4, "big")).digest()[:4], "big") / 2**31
            - 1.0
            for i in range(self.dim)
        ]
        norm = math.sqrt(sum(x * x for x in raw)) or 1.0
        return [x / norm for x in raw]


class EncoderModel(Protocol):
    # First parameter is positional-only: sentence-transformers names it `inputs` (6.x) or
    # `sentences` (older), and we only ever pass it positionally.
    def encode(
        self, texts: list[str], /, *, batch_size: int, normalize_embeddings: bool
    ) -> Any: ...


def _load_sentence_transformer(name: str) -> EncoderModel:
    from sentence_transformers import SentenceTransformer  # heavy import: only when needed

    return SentenceTransformer(name, device="cpu")


class SentenceTransformerEmbedder:
    """Local sentence-transformers model, loaded lazily once (thread-safe), L2-normalized output."""

    def __init__(
        self,
        model_name: str,
        *,
        dim: int,
        load_model: Callable[[str], EncoderModel] = _load_sentence_transformer,
    ) -> None:
        self.name = model_name
        self.dim = dim
        self._load_model = load_model
        self._model: EncoderModel | None = None
        self._lock = threading.Lock()

    def embed(self, texts: Sequence[str], *, kind: EmbedKind) -> list[list[float]]:
        prefix = BGE_QUERY_INSTRUCTION if kind == "query" and "bge" in self.name.lower() else ""
        vectors = self._model_instance().encode(
            [prefix + text for text in texts], batch_size=BATCH_SIZE, normalize_embeddings=True
        )
        return [[float(x) for x in vector] for vector in vectors]

    def _model_instance(self) -> EncoderModel:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    self._model = self._load_model(self.name)
        return self._model
