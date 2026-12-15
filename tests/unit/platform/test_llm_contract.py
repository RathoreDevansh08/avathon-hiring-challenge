"""Provider contract: every LLMClient implementation must pass this suite.

A new provider is added as another entry in PROVIDERS. Live providers are marked
`integration` (and `requires_ollama` for the local Ollama service).
"""

from collections.abc import Callable
from typing import Any

import pytest
from pydantic import BaseModel

from knowledge_assistant.platform import Settings
from knowledge_assistant.platform.llm import (
    FakeLLM,
    LLMClient,
    LLMTransientError,
    Message,
    RawCompletion,
    create_llm,
)

HELLO_PROMPT = "Say hello in one short sentence."
CAPITAL_PROMPT = 'What is the capital of France? Reply only with JSON like {"city": "..."}.'


class Capital(BaseModel):
    city: str


def _fake() -> LLMClient:
    return FakeLLM(
        responses={"capital of France": Capital(city="Paris")},
        default="Hello there!",
    )


def _ollama() -> LLMClient:
    return create_llm(Settings(llm_provider="ollama"))


def _openai_compatible() -> LLMClient:
    return create_llm(Settings(llm_provider="openai_compatible"))


PROVIDERS = [
    pytest.param(_fake, id="fake"),
    pytest.param(
        _ollama, id="ollama", marks=[pytest.mark.integration, pytest.mark.requires_ollama]
    ),
    pytest.param(
        _openai_compatible,
        id="openai_compatible",
        marks=[pytest.mark.integration, pytest.mark.requires_llm_api],
    ),
]


@pytest.fixture(params=PROVIDERS)
def llm(request: pytest.FixtureRequest) -> LLMClient:
    factory: Callable[[], LLMClient] = request.param
    return factory()


def test_text_completion_returns_text_model_usage_and_latency(llm: LLMClient) -> None:
    result = llm.complete(
        [Message(role="user", content=HELLO_PROMPT)], tier="fast", temperature=0, max_tokens=50
    )

    assert result.text.strip()
    assert result.parsed is None
    assert result.model
    assert result.usage.input_tokens > 0
    assert result.usage.output_tokens > 0
    assert result.latency_ms >= 0


@pytest.mark.parametrize("tier", ["fast", "smart"])
def test_structured_output_parses_into_the_response_model(llm: LLMClient, tier: str) -> None:
    result = llm.complete(
        [Message(role="user", content=CAPITAL_PROMPT)],
        tier="fast" if tier == "fast" else "smart",
        temperature=0,
        max_tokens=50,
        response_model=Capital,
    )

    assert isinstance(result.parsed, Capital)
    assert "paris" in result.parsed.city.lower()


def test_a_transient_failure_is_retried_transparently(
    llm: LLMClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_call = llm._complete_raw
    attempts = 0

    def flaky_call(*args: Any, **kwargs: Any) -> RawCompletion:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise LLMTransientError("simulated 503 from provider")
        return real_call(*args, **kwargs)

    monkeypatch.setattr(llm, "_complete_raw", flaky_call)
    monkeypatch.setattr(llm, "_sleep", lambda _seconds: None)

    result = llm.complete(
        [Message(role="user", content=HELLO_PROMPT)], tier="fast", temperature=0, max_tokens=50
    )

    assert result.text.strip()
    assert attempts == 2


def test_as_langchain_returns_an_invocable_chat_model(llm: LLMClient) -> None:
    reply = llm.as_langchain(tier="fast", temperature=0).invoke(HELLO_PROMPT)

    assert isinstance(reply.content, str)
    assert reply.content.strip()
