"""Local ML models (embedder, reranker) behind small interfaces, with deterministic fakes."""

from collections.abc import Callable
from functools import lru_cache

from knowledge_assistant.platform.models.embedder import (
    BGE_QUERY_INSTRUCTION,
    Embedder,
    EmbedKind,
    FakeEmbedder,
    SentenceTransformerEmbedder,
)
from knowledge_assistant.platform.settings import Settings, get_settings

EMBEDDERS: dict[str, Callable[[Settings], Embedder]] = {
    "fake": lambda settings: FakeEmbedder(dim=settings.embedding_dim),
    "sentence-transformers": lambda settings: SentenceTransformerEmbedder(
        settings.embedding_model, dim=settings.embedding_dim
    ),
}


class UnknownEmbedderError(ValueError):
    """`EMBEDDING_PROVIDER` names an embedder that is not registered."""


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    """Process-wide embedder for `EMBEDDING_PROVIDER`; the model itself loads on first use."""
    settings = get_settings()
    try:
        factory = EMBEDDERS[settings.embedding_provider]
    except KeyError:
        raise UnknownEmbedderError(
            f"Unknown EMBEDDING_PROVIDER {settings.embedding_provider!r}; "
            f"valid providers: {', '.join(sorted(EMBEDDERS))}"
        ) from None
    return factory(settings)


__all__ = [
    "BGE_QUERY_INSTRUCTION",
    "EMBEDDERS",
    "EmbedKind",
    "Embedder",
    "FakeEmbedder",
    "SentenceTransformerEmbedder",
    "UnknownEmbedderError",
    "get_embedder",
]
