"""Hosted open-weight models over any OpenAI-compatible chat-completions API.

Default endpoint is Groq. OpenRouter, Cerebras, Together or a self-hosted vLLM/TGI server work by
changing LLM_BASE_URL and the LLM_MODEL_* names. The SDK's own retries are disabled so the
platform retry policy (with Retry-After) is the only one in play.
"""

import json
from collections.abc import Sequence
from typing import Any

import httpx2
import openai
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI
from openai import Omit, OpenAI, omit
from openai.types.chat import ChatCompletionMessageParam
from openai.types.shared_params import ResponseFormatJSONObject
from pydantic import SecretStr

from knowledge_assistant.platform.llm.base import LLMClient, Message, RawCompletion, Tier, Usage
from knowledge_assistant.platform.llm.errors import (
    LLMConfigurationError,
    LLMError,
    LLMTimeout,
    LLMTransientError,
)
from knowledge_assistant.platform.llm.retry import RetryPolicy
from knowledge_assistant.platform.settings import Settings

JSON_INSTRUCTION = (
    "Reply only with a single JSON object (no prose, no markdown) that matches this JSON schema:\n"
    "{schema}"
)


def map_openai_error(exc: Exception) -> LLMError:
    """Translate SDK/transport failures into the provider-neutral hierarchy."""
    # APITimeoutError subclasses APIConnectionError, so it must be checked first.
    if isinstance(exc, openai.APITimeoutError):
        return LLMTimeout(f"LLM API request timed out: {exc}")
    if isinstance(exc, openai.APIConnectionError):
        return LLMTransientError(f"LLM API unreachable: {exc}")
    if isinstance(exc, openai.APIStatusError):
        status = exc.status_code
        if status == 429 or status >= 500:
            return LLMTransientError(
                f"LLM API {status}: {exc.message}", retry_after_s=_retry_after_s(exc.response)
            )
        if status in (401, 403):
            return LLMConfigurationError(
                f"LLM API {status}: authentication failed. Check LLM_API_KEY and LLM_BASE_URL."
            )
        return LLMError(f"LLM API {status}: {exc.message}")
    return LLMError(f"LLM API call failed: {type(exc).__name__}: {exc}")


def _retry_after_s(response: httpx2.Response) -> float | None:
    value = response.headers.get("retry-after")
    try:
        return float(value) if value is not None else None
    except ValueError:  # HTTP-date form; fall back to our own backoff
        return None


def _to_openai(message: Message) -> ChatCompletionMessageParam:
    if message.role == "system":
        return {"role": "system", "content": message.content}
    if message.role == "assistant":
        return {"role": "assistant", "content": message.content}
    return {"role": "user", "content": message.content}


class OpenAICompatibleLLMClient(LLMClient):
    def __init__(
        self,
        settings: Settings,
        *,
        retry_policy: RetryPolicy | None = None,
        http_client: httpx2.Client | None = None,
    ) -> None:
        super().__init__(retry_policy=retry_policy)
        api_key = settings.llm_api_key.get_secret_value() if settings.llm_api_key else ""
        if not api_key:
            raise LLMConfigurationError(
                "LLM_API_KEY is not set. Add it to .env for LLM_PROVIDER=openai_compatible "
                f"({settings.llm_base_url})."
            )
        self._base_url = settings.llm_base_url
        self._api_key = api_key
        self._timeout_s = settings.llm_timeout_s
        self._models: dict[Tier, str] = {
            "smart": settings.llm_model_smart,
            "fast": settings.llm_model_fast,
        }
        self._client = OpenAI(
            base_url=self._base_url,
            api_key=api_key,
            timeout=self._timeout_s,
            max_retries=0,
            http_client=http_client,
        )

    def _complete_raw(
        self,
        messages: Sequence[Message],
        *,
        tier: Tier,
        temperature: float,
        max_tokens: int,
        json_schema: dict[str, Any] | None,
    ) -> RawCompletion:
        payload = [_to_openai(m) for m in messages]
        response_format: ResponseFormatJSONObject | Omit = omit
        if json_schema is not None:
            instruction = JSON_INSTRUCTION.format(schema=json.dumps(json_schema))
            payload.insert(0, {"role": "system", "content": instruction})
            response_format = {"type": "json_object"}
        try:
            response = self._client.chat.completions.create(
                model=self._models[tier],
                messages=payload,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
            )
        except openai.APIError as exc:
            raise map_openai_error(exc) from exc

        usage = Usage(
            input_tokens=response.usage.prompt_tokens if response.usage else 0,
            output_tokens=response.usage.completion_tokens if response.usage else 0,
        )
        content = response.choices[0].message.content if response.choices else None
        return RawCompletion(text=content or "", model=response.model, usage=usage)

    def as_langchain(self, *, tier: Tier, temperature: float) -> BaseChatModel:
        return ChatOpenAI(
            model=self._models[tier],
            base_url=self._base_url,
            api_key=SecretStr(self._api_key),
            temperature=temperature,
            timeout=self._timeout_s,
            max_retries=2,
        )
