"""OpenAI-compatible provider against a mock HTTP transport (no network, no key needed)."""

import json
from collections.abc import Callable

import httpx2 as httpx
import pytest
from pydantic import BaseModel

from knowledge_assistant.platform import Settings
from knowledge_assistant.platform.llm import (
    LLMConfigurationError,
    LLMError,
    LLMTimeout,
    LLMTransientError,
    Message,
    RetryPolicy,
)
from knowledge_assistant.platform.llm.providers.openai_compatible import (
    OpenAICompatibleLLMClient,
)

NO_RETRY = RetryPolicy(max_attempts=1)


class Capital(BaseModel):
    city: str


def _completion(content: str, *, model: str = "test-fast-model") -> dict[str, object]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
    }


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("NEO4J_PASSWORD", "unused")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL_SMART", "test-smart-model")
    monkeypatch.setenv("LLM_MODEL_FAST", "test-fast-model")
    return Settings(_env_file=None)


def _client(
    settings: Settings, handler: Callable[[httpx.Request], httpx.Response]
) -> tuple[OpenAICompatibleLLMClient, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def recording(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    http_client = httpx.Client(transport=httpx.MockTransport(recording))
    llm = OpenAICompatibleLLMClient(settings, retry_policy=NO_RETRY, http_client=http_client)
    return llm, seen


def _ask(llm: OpenAICompatibleLLMClient, tier: str = "fast") -> str:
    result = llm.complete(
        [Message(role="user", content="hi")],
        tier="fast" if tier == "fast" else "smart",
        temperature=0,
        max_tokens=10,
    )
    return result.text


def test_text_completion_returns_content_model_and_usage(settings: Settings) -> None:
    llm, seen = _client(settings, lambda _req: httpx.Response(200, json=_completion("Hello!")))

    result = llm.complete(
        [Message(role="user", content="hi")], tier="fast", temperature=0.2, max_tokens=10
    )

    assert result.text == "Hello!"
    assert result.model == "test-fast-model"
    assert (result.usage.input_tokens, result.usage.output_tokens) == (12, 3)
    body = json.loads(seen[0].content)
    assert body["model"] == "test-fast-model"
    assert body["temperature"] == 0.2
    assert body["max_tokens"] == 10
    assert "response_format" not in body
    assert seen[0].headers["authorization"] == "Bearer test-key"
    assert str(seen[0].url) == "https://api.groq.com/openai/v1/chat/completions"


def test_tiers_map_to_the_configured_models(settings: Settings) -> None:
    llm, seen = _client(settings, lambda _req: httpx.Response(200, json=_completion("ok")))

    _ask(llm, tier="smart")

    assert json.loads(seen[0].content)["model"] == "test-smart-model"


def test_structured_output_uses_json_mode_with_the_schema_in_a_system_message(
    settings: Settings,
) -> None:
    llm, seen = _client(
        settings, lambda _req: httpx.Response(200, json=_completion('{"city": "Paris"}'))
    )

    result = llm.complete(
        [Message(role="user", content="capital of France?")],
        tier="fast",
        temperature=0,
        max_tokens=20,
        response_model=Capital,
    )

    assert result.parsed == Capital(city="Paris")
    body = json.loads(seen[0].content)
    assert body["response_format"] == {"type": "json_object"}
    system = body["messages"][0]
    assert system["role"] == "system"
    assert "JSON" in system["content"]
    assert '"city"' in system["content"]
    assert body["messages"][1] == {"role": "user", "content": "capital of France?"}


def test_rate_limit_is_transient_and_carries_retry_after(settings: Settings) -> None:
    llm, _ = _client(
        settings,
        lambda _req: httpx.Response(
            429, headers={"retry-after": "7"}, json={"error": {"message": "rate limited"}}
        ),
    )

    with pytest.raises(LLMTransientError) as raised:
        _ask(llm)
    assert raised.value.retry_after_s == 7.0


@pytest.mark.parametrize("status", [500, 502, 503])
def test_server_errors_are_transient(settings: Settings, status: int) -> None:
    llm, _ = _client(settings, lambda _req: httpx.Response(status, json={"error": {}}))

    with pytest.raises(LLMTransientError):
        _ask(llm)


def test_connection_failure_is_transient(settings: Settings) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    llm, _ = _client(settings, refuse)

    with pytest.raises(LLMTransientError):
        _ask(llm)


def test_timeout_becomes_llm_timeout(settings: Settings) -> None:
    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    llm, _ = _client(settings, slow)

    with pytest.raises(LLMTimeout):
        _ask(llm)


@pytest.mark.parametrize("status", [401, 403])
def test_auth_failures_are_configuration_errors_naming_the_key(
    settings: Settings, status: int
) -> None:
    llm, _ = _client(settings, lambda _req: httpx.Response(status, json={"error": {}}))

    with pytest.raises(LLMConfigurationError, match="LLM_API_KEY"):
        _ask(llm)


def test_other_client_errors_are_permanent(settings: Settings) -> None:
    llm, _ = _client(settings, lambda _req: httpx.Response(400, json={"error": {}}))

    with pytest.raises(LLMError) as raised:
        _ask(llm)
    assert not isinstance(raised.value, LLMTransientError | LLMConfigurationError)


def test_missing_api_key_fails_fast_with_a_clear_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NEO4J_PASSWORD", "unused")
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    with pytest.raises(LLMConfigurationError, match="LLM_API_KEY"):
        OpenAICompatibleLLMClient(Settings(_env_file=None))
