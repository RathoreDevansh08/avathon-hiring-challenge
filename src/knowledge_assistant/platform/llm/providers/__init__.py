"""Provider registry. Adding a provider = one module here + one PROVIDERS entry + `.env`.

This package is the only place allowed to import provider SDKs (enforced by import-linter).
"""

from collections.abc import Callable
from functools import lru_cache

from knowledge_assistant.platform.llm.base import LLMClient
from knowledge_assistant.platform.llm.fake import FakeLLM
from knowledge_assistant.platform.settings import Settings, get_settings

ProviderFactory = Callable[[Settings], LLMClient]

PROVIDERS: dict[str, ProviderFactory] = {
    "fake": lambda _settings: FakeLLM(),
}


class UnknownProviderError(ValueError):
    """`LLM_PROVIDER` names a provider that is not registered."""


def create_llm(settings: Settings) -> LLMClient:
    try:
        factory = PROVIDERS[settings.llm_provider]
    except KeyError:
        raise UnknownProviderError(
            f"Unknown LLM_PROVIDER {settings.llm_provider!r}; "
            f"valid providers: {', '.join(sorted(PROVIDERS))}"
        ) from None
    return factory(settings)


@lru_cache(maxsize=1)
def get_llm() -> LLMClient:
    """Process-wide LLM client for the configured `LLM_PROVIDER`."""
    return create_llm(get_settings())
