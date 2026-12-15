"""Deterministic in-process LLM for tests and the provider swap drill."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import BaseModel, ConfigDict

from knowledge_assistant.platform.llm.base import LLMClient, Message, RawCompletion, Tier, Usage
from knowledge_assistant.platform.llm.retry import RetryPolicy

_LANGCHAIN_ROLES: dict[str, Any] = {"system": "system", "human": "user", "ai": "assistant"}


@dataclass(frozen=True)
class FakeCall:
    messages: tuple[Message, ...]
    tier: Tier
    temperature: float
    max_tokens: int
    json_schema: dict[str, Any] | None


class FakeLLM(LLMClient):
    """Replies with the first scripted response whose key occurs in the last user message.

    Token usage is approximated by whitespace word counts. Every call is recorded in `calls`.
    """

    def __init__(
        self,
        responses: Mapping[str, str | BaseModel] | None = None,
        *,
        default: str = "This is a fake response.",
        model: str = "fake-model",
        retry_policy: RetryPolicy | None = None,
    ) -> None:
        super().__init__(retry_policy=retry_policy)
        self._responses = {
            key: reply.model_dump_json() if isinstance(reply, BaseModel) else reply
            for key, reply in (responses or {}).items()
        }
        self._default = default
        self._model = model
        self.calls: list[FakeCall] = []

    def _complete_raw(
        self,
        messages: Sequence[Message],
        *,
        tier: Tier,
        temperature: float,
        max_tokens: int,
        json_schema: dict[str, Any] | None,
    ) -> RawCompletion:
        self.calls.append(FakeCall(tuple(messages), tier, temperature, max_tokens, json_schema))
        prompt = next((m.content for m in reversed(messages) if m.role == "user"), "")
        text = next(
            (reply for key, reply in self._responses.items() if key in prompt), self._default
        )
        usage = Usage(
            input_tokens=sum(len(m.content.split()) for m in messages),
            output_tokens=len(text.split()),
        )
        return RawCompletion(text=text, model=f"{self._model}:{tier}", usage=usage)

    def as_langchain(self, *, tier: Tier, temperature: float) -> BaseChatModel:
        return _FakeChatModel(client=self, tier=tier, temperature=temperature)


class _FakeChatModel(BaseChatModel):
    """LangChain adapter that routes through FakeLLM, so scripted responses apply in graphs too."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    client: FakeLLM
    tier: Tier
    temperature: float
    max_tokens: int = 1024

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        converted = [
            Message(role=_LANGCHAIN_ROLES[m.type], content=str(m.content)) for m in messages
        ]
        result = self.client.complete(
            converted, tier=self.tier, temperature=self.temperature, max_tokens=self.max_tokens
        )
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=result.text))])
