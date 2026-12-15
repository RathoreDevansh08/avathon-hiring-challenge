"""LLM interface, fake implementation and provider registry.

Callers choose a tier (`smart` / `fast`), never a concrete model name.
"""

from knowledge_assistant.platform.llm.base import (
    LLMClient,
    LLMError,
    LLMOutputInvalid,
    LLMResult,
    Message,
    RawCompletion,
    Tier,
    Usage,
)
from knowledge_assistant.platform.llm.fake import FakeCall, FakeLLM
from knowledge_assistant.platform.llm.providers import (
    PROVIDERS,
    UnknownProviderError,
    create_llm,
    get_llm,
)

__all__ = [
    "PROVIDERS",
    "FakeCall",
    "FakeLLM",
    "LLMClient",
    "LLMError",
    "LLMOutputInvalid",
    "LLMResult",
    "Message",
    "RawCompletion",
    "Tier",
    "Usage",
    "UnknownProviderError",
    "create_llm",
    "get_llm",
]
