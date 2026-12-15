"""Ollama/HTTP failures map onto the provider-neutral error hierarchy (no service needed)."""

import httpx
import pytest
from ollama import ResponseError

from knowledge_assistant.platform.llm import LLMError, LLMTimeout, LLMTransientError
from knowledge_assistant.platform.llm.providers.ollama import map_ollama_error


@pytest.mark.parametrize("status", [429, 500, 502, 503])
def test_rate_limits_and_server_errors_are_transient(status: int) -> None:
    mapped = map_ollama_error(ResponseError("busy", status_code=status))

    assert isinstance(mapped, LLMTransientError)


def test_connection_refused_is_transient() -> None:
    assert isinstance(map_ollama_error(ConnectionError("refused")), LLMTransientError)
    assert isinstance(map_ollama_error(httpx.ConnectError("refused")), LLMTransientError)


def test_http_timeout_becomes_llm_timeout() -> None:
    assert isinstance(map_ollama_error(httpx.ReadTimeout("slow")), LLMTimeout)


def test_missing_model_is_a_permanent_error_with_a_pull_hint() -> None:
    mapped = map_ollama_error(ResponseError("model 'x' not found", status_code=404))

    assert type(mapped) is LLMError
    assert "pull-models" in str(mapped)


def test_other_client_errors_are_permanent() -> None:
    mapped = map_ollama_error(ResponseError("bad request", status_code=400))

    assert type(mapped) is LLMError
