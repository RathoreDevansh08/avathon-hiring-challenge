"""Local ML models (embedder, reranker) behind small interfaces, with deterministic fakes."""

from collections.abc import Callable, Mapping
from functools import lru_cache

from knowledge_assistant.platform.models.embedder import (
    BGE_QUERY_INSTRUCTION,
    Embedder,
    EmbedKind,
    FakeEmbedder,
    SentenceTransformerEmbedder,
)
from knowledge_assistant.platform.models.reranker import (
    CrossEncoderReranker,
    FakeReranker,
    Reranker,
)
from knowledge_assistant.platform.settings import Settings, get_settings

EMBEDDERS: dict[str, Callable[[Settings], Embedder]] = {
    "fake": lambda settings: FakeEmbedder(dim=settings.embedding_dim),
    "sentence-transformers": lambda settings: SentenceTransformerEmbedder(
        settings.embedding_model, dim=settings.embedding_dim
    ),
}

RERANKERS: dict[str, Callable[[Settings], Reranker]] = {
    "fake": lambda _settings: FakeReranker(),
    "cross-encoder": lambda settings: CrossEncoderReranker(settings.reranker_model),
}


class UnknownEmbedderError(ValueError):
    """`EMBEDDING_PROVIDER` names an embedder that is not registered."""


class UnknownRerankerError(ValueError):
    """`RERANKER_PROVIDER` names a reranker that is not registered."""


def _factory[T](
    registry: Mapping[str, Callable[[Settings], T]],
    name: str,
    setting: str,
    error: type[ValueError],
) -> Callable[[Settings], T]:
    try:
        return registry[name]
    except KeyError:
        raise error(
            f"Unknown {setting} {name!r}; valid providers: {', '.join(sorted(registry))}"
        ) from None


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    """Process-wide embedder for `EMBEDDING_PROVIDER`; the model itself loads on first use."""
    settings = get_settings()
    factory = _factory(
        EMBEDDERS, settings.embedding_provider, "EMBEDDING_PROVIDER", UnknownEmbedderError
    )
    return factory(settings)


@lru_cache(maxsize=1)
def get_reranker() -> Reranker:
    """Process-wide reranker for `RERANKER_PROVIDER`; the model itself loads on first use."""
    settings = get_settings()
    factory = _factory(
        RERANKERS, settings.reranker_provider, "RERANKER_PROVIDER", UnknownRerankerError
    )
    return factory(settings)


__all__ = [
    "BGE_QUERY_INSTRUCTION",
    "EMBEDDERS",
    "RERANKERS",
    "CrossEncoderReranker",
    "EmbedKind",
    "Embedder",
    "FakeEmbedder",
    "FakeReranker",
    "Reranker",
    "SentenceTransformerEmbedder",
    "UnknownEmbedderError",
    "UnknownRerankerError",
    "get_embedder",
    "get_reranker",
]
