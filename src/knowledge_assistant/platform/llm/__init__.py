"""LLM interface, fake implementation and provider registry.

Callers choose a tier (`smart` / `fast`), never a concrete model name.
"""

from knowledge_assistant.platform.llm.base import (
    LLMClient,
    LLMResult,
    Message,
    RawCompletion,
    Tier,
    Usage,
)
from knowledge_assistant.platform.llm.errors import (
    LLMConfigurationError,
    LLMError,
    LLMOutputInvalid,
    LLMTimeout,
    LLMTransientError,
)
from knowledge_assistant.platform.llm.fake import FakeCall, FakeLLM
from knowledge_assistant.platform.llm.providers import (
    PROVIDERS,
    UnknownProviderError,
    create_llm,
    get_llm,
)
from knowledge_assistant.platform.llm.retry import RetryPolicy, backoff_delay, call_with_retry

__all__ = [
    "PROVIDERS",
    "FakeCall",
    "FakeLLM",
    "LLMClient",
    "LLMConfigurationError",
    "LLMError",
    "LLMOutputInvalid",
    "LLMResult",
    "LLMTimeout",
    "LLMTransientError",
    "Message",
    "RawCompletion",
    "RetryPolicy",
    "Tier",
    "Usage",
    "UnknownProviderError",
    "backoff_delay",
    "call_with_retry",
    "create_llm",
    "get_llm",
]
