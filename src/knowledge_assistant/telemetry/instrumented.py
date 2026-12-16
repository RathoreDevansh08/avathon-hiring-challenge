"""`InstrumentedLLMClient`: records one `llm_calls` row per model call of a wrapped client.

The wrapper overrides only `_complete_raw`, so `LLMClient.complete` (retries, structured
output, the repair call) runs unchanged and every attempt, including failed and repair calls,
becomes its own row. LangChain models from `as_langchain` get a callback handler that records
their calls the same way, so LangGraph nodes are covered too.
"""

import os
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import structlog
from langchain_core.callbacks import BaseCallbackHandler, BaseCallbackManager
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration
from langchain_core.outputs import LLMResult as LangChainResult

from knowledge_assistant.platform import LLMClient, Message, Tier, get_settings
from knowledge_assistant.platform.llm import RawCompletion
from knowledge_assistant.telemetry.context import Span, current_span
from knowledge_assistant.telemetry.records import TelemetryRecord
from knowledge_assistant.telemetry.service import (
    LLMCallFacts,
    error_text,
    llm_call_record,
    prompt_hash,
    render_prompt,
)

Emit = Callable[[TelemetryRecord], None]

UNKNOWN_MODEL = "unknown"

_log = structlog.get_logger(__name__)


def _settings_store_prompts() -> bool:
    try:
        return get_settings().telemetry_store_prompts
    except Exception:
        # Settings that fail to load must not break the LLM path; default to the safe choice.
        return False


class InstrumentedLLMClient(LLMClient):
    def __init__(
        self,
        inner: LLMClient,
        *,
        module: str,
        emit: Emit,
        store_prompts: bool | None = None,
        provider: str | None = None,
    ) -> None:
        # Share the wrapped client's retry policy and clocks, so retries behave identically.
        super().__init__(
            retry_policy=inner.retry_policy,
            sleep=inner._sleep,
            clock=inner._clock,
            rand=inner._rand,
        )
        self.inner = inner
        self.module = module
        self.provider = provider or type(inner).__name__
        self.store_prompts = _settings_store_prompts() if store_prompts is None else store_prompts
        self._emit = emit

    def _complete_raw(
        self,
        messages: Sequence[Message],
        *,
        tier: Tier,
        temperature: float,
        max_tokens: int,
        json_schema: dict[str, Any] | None,
    ) -> RawCompletion:
        pairs = [(m.role, m.content) for m in messages]
        span = current_span()
        started = time.perf_counter()
        try:
            raw = self.inner._complete_raw(
                messages,
                tier=tier,
                temperature=temperature,
                max_tokens=max_tokens,
                json_schema=json_schema,
            )
        except Exception as exc:
            self._record(
                pairs, json_schema, span, started, tier, temperature, max_tokens, error=exc
            )
            raise
        self._record(pairs, json_schema, span, started, tier, temperature, max_tokens, raw=raw)
        return raw

    def as_langchain(self, *, tier: Tier, temperature: float) -> BaseChatModel:
        model = self.inner.as_langchain(tier=tier, temperature=temperature)
        handler = LangChainCallRecorder(self, tier=tier, temperature=temperature)
        try:
            return _with_handler(model, handler)
        except Exception:
            _log.exception("telemetry_langchain_instrumentation_failed")
            return model

    def _record(
        self,
        pairs: Sequence[tuple[str, str]],
        json_schema: dict[str, Any] | None,
        span: Span | None,
        started: float,
        tier: Tier,
        temperature: float,
        max_tokens: int,
        *,
        raw: RawCompletion | None = None,
        error: BaseException | None = None,
    ) -> None:
        latency_ms = (time.perf_counter() - started) * 1000
        try:
            self.record(
                LLMCallFacts(
                    module=self.module,
                    provider=self.provider,
                    model=raw.model if raw else UNKNOWN_MODEL,
                    tier=tier,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    input_tokens=raw.usage.input_tokens if raw else 0,
                    output_tokens=raw.usage.output_tokens if raw else 0,
                    latency_ms=latency_ms,
                    prompt_hash=prompt_hash(pairs, json_schema),
                    prompt_text=render_prompt(pairs) if self.store_prompts else None,
                    response_text=raw.text if raw and self.store_prompts else None,
                    error=error_text(error) if error is not None else None,
                ),
                span,
            )
        except Exception:
            _log.exception("telemetry_llm_record_failed")

    def record(self, facts: LLMCallFacts, span: Span | None) -> None:
        """Emit one `llm_calls` row. Never raises."""
        try:
            self._emit(
                llm_call_record(
                    facts,
                    span=span,
                    store_prompts=self.store_prompts,
                    created_at=datetime.now(UTC),
                )
            )
        except Exception:
            _log.exception("telemetry_llm_record_failed")


@dataclass
class _PendingRun:
    started: float
    span: Span | None
    pairs: list[tuple[str, str]]
    max_tokens: int


class LangChainCallRecorder(BaseCallbackHandler):
    """Records chat-model calls made through LangChain/LangGraph as `llm_calls` rows."""

    run_inline = True  # cheap, and keeps the caller's contextvars (the active span)

    def __init__(self, client: InstrumentedLLMClient, *, tier: Tier, temperature: float) -> None:
        self._client = client
        self._tier = tier
        self._temperature = temperature
        self._pending: dict[UUID, _PendingRun] = {}
        self._lock = threading.Lock()

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        try:
            params = kwargs.get("invocation_params") or {}
            max_tokens = params.get("max_tokens") or params.get("num_predict") or 0
            pairs = [(m.type, str(m.content)) for batch in messages for m in batch]
            run = _PendingRun(time.perf_counter(), current_span(), pairs, int(max_tokens))
            with self._lock:
                self._pending[run_id] = run
        except Exception:
            _log.exception("telemetry_llm_record_failed")

    def on_llm_end(
        self,
        response: LangChainResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> Any:
        try:
            run = self._pop(run_id)
            if run is None:
                return
            text, model, input_tokens, output_tokens = _summarize_result(response)
            self._client.record(
                self._facts(run, model, input_tokens, output_tokens, text, None), run.span
            )
        except Exception:
            _log.exception("telemetry_llm_record_failed")

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> Any:
        try:
            run = self._pop(run_id)
            if run is None:
                return
            self._client.record(
                self._facts(run, UNKNOWN_MODEL, 0, 0, None, error_text(error)), run.span
            )
        except Exception:
            _log.exception("telemetry_llm_record_failed")

    def _pop(self, run_id: UUID) -> _PendingRun | None:
        with self._lock:
            return self._pending.pop(run_id, None)

    def _facts(
        self,
        run: _PendingRun,
        model: str,
        input_tokens: int,
        output_tokens: int,
        text: str | None,
        error: str | None,
    ) -> LLMCallFacts:
        store = self._client.store_prompts
        return LLMCallFacts(
            module=self._client.module,
            provider=self._client.provider,
            model=model,
            tier=self._tier,
            temperature=self._temperature,
            max_tokens=run.max_tokens,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=(time.perf_counter() - run.started) * 1000,
            prompt_hash=prompt_hash(run.pairs, None),
            prompt_text=render_prompt(run.pairs) if store else None,
            response_text=text if store else None,
            error=error,
        )


def _summarize_result(response: LangChainResult) -> tuple[str, str, int, int]:
    """(text, model, input_tokens, output_tokens) from a LangChain result, best effort."""
    texts: list[str] = []
    model = ""
    input_tokens = output_tokens = 0
    for generation in (g for batch in response.generations for g in batch):
        texts.append(generation.text)
        if isinstance(generation, ChatGeneration):
            message = generation.message
            if isinstance(message, AIMessage) and message.usage_metadata:
                input_tokens += message.usage_metadata["input_tokens"]
                output_tokens += message.usage_metadata["output_tokens"]
            model = model or str(message.response_metadata.get("model_name", ""))
    llm_output = response.llm_output or {}
    if not input_tokens and not output_tokens:
        token_usage = llm_output.get("token_usage") or {}
        input_tokens = int(token_usage.get("prompt_tokens", 0))
        output_tokens = int(token_usage.get("completion_tokens", 0))
    model = model or str(llm_output.get("model_name") or UNKNOWN_MODEL)
    return "".join(texts), model, input_tokens, output_tokens


def _with_handler(model: BaseChatModel, handler: BaseCallbackHandler) -> BaseChatModel:
    """A copy of `model` whose callbacks include `handler` (the original is left untouched)."""
    existing = model.callbacks
    if isinstance(existing, BaseCallbackManager):
        manager = existing.copy()
        manager.add_handler(handler, inherit=True)
        return model.model_copy(update={"callbacks": manager})
    return model.model_copy(update={"callbacks": [*(existing or []), handler]})


_langsmith_lock = threading.Lock()
_langsmith_checked = False


def enable_langsmith_if_configured() -> bool:
    """Turn on LangChain/LangGraph tracing to LangSmith when `LANGSMITH_API_KEY` is set.

    Settings are the only reader of the environment; this only exports what LangChain expects.
    Values the operator set explicitly are left alone. Returns whether tracing is enabled.
    """
    global _langsmith_checked
    with _langsmith_lock:
        try:
            key = get_settings().langsmith_api_key
        except Exception:
            return False
        if key is None:
            return False
        if not _langsmith_checked:
            secret = key.get_secret_value()
            os.environ.setdefault("LANGSMITH_TRACING", "true")
            os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
            os.environ.setdefault("LANGSMITH_API_KEY", secret)
            os.environ.setdefault("LANGCHAIN_API_KEY", secret)
            _langsmith_checked = True
        return True
