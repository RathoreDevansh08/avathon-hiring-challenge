"""Provider-neutral LLM interface.

Providers implement `_complete_raw` (one model call) and `as_langchain`. Everything shared —
timing, usage accounting, structured-output parsing and the one-shot repair retry — lives in
`LLMClient.complete`, so callers get identical behavior whichever provider is configured.
"""

import json
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeVar, overload

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, ConfigDict, ValidationError

Tier = Literal["smart", "fast"]
M = TypeVar("M", bound=BaseModel)

REPAIR_INSTRUCTION = (
    "Your previous reply did not match the required JSON schema.\n"
    "Validation error: {error}\n"
    "Reply again with only valid JSON matching this schema:\n{schema}"
)
_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


class Message(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: Literal["system", "user", "assistant"]
    content: str


class Usage(BaseModel):
    model_config = ConfigDict(frozen=True)

    input_tokens: int
    output_tokens: int

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


@dataclass(frozen=True)
class LLMResult[T]:
    text: str
    parsed: T
    model: str
    usage: Usage
    latency_ms: float


@dataclass(frozen=True)
class RawCompletion:
    """What a provider returns for a single model call."""

    text: str
    model: str
    usage: Usage


class LLMError(Exception):
    """Base class for LLM failures."""


class LLMOutputInvalid(LLMError):
    """The model's reply did not match the requested schema, even after one repair attempt."""


class LLMClient(ABC):
    @overload
    def complete(
        self,
        messages: Sequence[Message],
        *,
        tier: Tier,
        temperature: float,
        max_tokens: int,
        response_model: None = None,
    ) -> LLMResult[None]: ...

    @overload
    def complete(
        self,
        messages: Sequence[Message],
        *,
        tier: Tier,
        temperature: float,
        max_tokens: int,
        response_model: type[M],
    ) -> LLMResult[M]: ...

    def complete(
        self,
        messages: Sequence[Message],
        *,
        tier: Tier,
        temperature: float,
        max_tokens: int,
        response_model: type[M] | None = None,
    ) -> LLMResult[M] | LLMResult[None]:
        started = time.perf_counter()
        schema = response_model.model_json_schema() if response_model else None
        conversation = list(messages)
        raw = self._complete_raw(
            conversation,
            tier=tier,
            temperature=temperature,
            max_tokens=max_tokens,
            json_schema=schema,
        )
        usage = raw.usage

        if response_model is None:
            return LLMResult(raw.text, None, raw.model, usage, _elapsed_ms(started))

        try:
            parsed = _parse(response_model, raw.text)
        except ValidationError as first_error:
            conversation += [
                Message(role="assistant", content=raw.text),
                Message(
                    role="user",
                    content=REPAIR_INSTRUCTION.format(
                        error=_summarize(first_error), schema=json.dumps(schema)
                    ),
                ),
            ]
            raw = self._complete_raw(
                conversation,
                tier=tier,
                temperature=temperature,
                max_tokens=max_tokens,
                json_schema=schema,
            )
            usage = usage + raw.usage
            try:
                parsed = _parse(response_model, raw.text)
            except ValidationError as second_error:
                raise LLMOutputInvalid(
                    f"{response_model.__name__} still invalid after repair: "
                    f"{_summarize(second_error)}"
                ) from second_error

        return LLMResult(raw.text, parsed, raw.model, usage, _elapsed_ms(started))

    @abstractmethod
    def _complete_raw(
        self,
        messages: Sequence[Message],
        *,
        tier: Tier,
        temperature: float,
        max_tokens: int,
        json_schema: dict[str, Any] | None,
    ) -> RawCompletion:
        """Make exactly one model call. `json_schema` is set when structured output is wanted."""

    @abstractmethod
    def as_langchain(self, *, tier: Tier, temperature: float) -> BaseChatModel:
        """A LangChain chat model bound to this provider, for LangGraph nodes."""


def _parse[ModelT: BaseModel](response_model: type[ModelT], text: str) -> ModelT:
    fenced = _FENCE.match(text)
    return response_model.model_validate_json(fenced.group(1) if fenced else text)


def _summarize(error: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(map(str, e['loc'])) or '<root>'}: {e['msg']}" for e in error.errors()
    )


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000
