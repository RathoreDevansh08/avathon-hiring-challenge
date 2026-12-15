"""Ollama provider: local, free, open-source models over the Ollama HTTP API."""

from collections.abc import Callable, Sequence
from typing import Any

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama
from ollama import Client, ResponseError

from knowledge_assistant.platform.llm.base import LLMClient, Message, RawCompletion, Tier, Usage
from knowledge_assistant.platform.llm.errors import LLMError, LLMTimeout, LLMTransientError
from knowledge_assistant.platform.llm.retry import RetryPolicy
from knowledge_assistant.platform.settings import Settings


def map_ollama_error(exc: Exception) -> LLMError:
    """Translate SDK/transport failures into the provider-neutral hierarchy."""
    if isinstance(exc, httpx.TimeoutException):
        return LLMTimeout(f"Ollama request timed out: {exc}")
    if isinstance(exc, ConnectionError | httpx.ConnectError):
        return LLMTransientError(f"Ollama unreachable: {exc}")
    if isinstance(exc, ResponseError):
        if exc.status_code == 429 or exc.status_code >= 500:
            return LLMTransientError(f"Ollama {exc.status_code}: {exc.error}")
        if exc.status_code == 404:
            return LLMError(
                f"Ollama {exc.status_code}: {exc.error}. "
                "Run `python -m knowledge_assistant.platform pull-models`."
            )
        return LLMError(f"Ollama {exc.status_code}: {exc.error}")
    return LLMError(f"Ollama call failed: {type(exc).__name__}: {exc}")


class OllamaLLMClient(LLMClient):
    def __init__(self, settings: Settings, *, retry_policy: RetryPolicy | None = None) -> None:
        super().__init__(retry_policy=retry_policy)
        self._base_url = settings.ollama_base_url
        self._timeout_s = settings.llm_timeout_s
        self._models: dict[Tier, str] = {
            "smart": settings.ollama_model_smart,
            "fast": settings.ollama_model_fast,
        }
        self._client = Client(host=self._base_url, timeout=self._timeout_s)

    def _complete_raw(
        self,
        messages: Sequence[Message],
        *,
        tier: Tier,
        temperature: float,
        max_tokens: int,
        json_schema: dict[str, Any] | None,
    ) -> RawCompletion:
        try:
            response = self._client.chat(
                model=self._models[tier],
                messages=[{"role": m.role, "content": m.content} for m in messages],
                format=json_schema,
                options={"temperature": temperature, "num_predict": max_tokens},
            )
        except (ResponseError, ConnectionError, httpx.HTTPError) as exc:
            raise map_ollama_error(exc) from exc

        usage = Usage(
            input_tokens=response.prompt_eval_count or 0,
            output_tokens=response.eval_count or 0,
        )
        return RawCompletion(
            text=response.message.content or "",
            model=response.model or self._models[tier],
            usage=usage,
        )

    def as_langchain(self, *, tier: Tier, temperature: float) -> BaseChatModel:
        return ChatOllama(
            model=self._models[tier],
            base_url=self._base_url,
            temperature=temperature,
            client_kwargs={"timeout": self._timeout_s},
        )


def pull_models(settings: Settings, *, report: Callable[[str], None] = print) -> list[str]:
    """Ensure both tier models are present locally. Idempotent: present models are skipped."""
    client = Client(host=settings.ollama_base_url)
    present = {model.model for model in client.list().models}
    wanted = dict.fromkeys([settings.ollama_model_smart, settings.ollama_model_fast])
    pulled = []
    for name in wanted:
        if name in present:
            report(f"present  {name}")
            continue
        report(f"pulling  {name} ...")
        client.pull(name)
        pulled.append(name)
        report(f"pulled   {name}")
    return pulled
