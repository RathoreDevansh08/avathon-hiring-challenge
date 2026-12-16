from collections.abc import Sequence
from typing import Any

import pytest
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from knowledge_assistant.platform import FakeLLM, LLMClient, LLMTransientError, Message, Tier
from knowledge_assistant.platform.llm import RawCompletion, RetryPolicy
from knowledge_assistant.telemetry import InstrumentedLLMClient, flush, instrument, trace
from knowledge_assistant.telemetry.records import TelemetryRecord


class Answer(BaseModel):
    answer: str


def _calls(written: list[TelemetryRecord]) -> list[dict[str, Any]]:
    flush()
    return [dict(r.values) for r in written if r.table == "llm_calls"]


def _instrumented(inner: LLMClient, *, store_prompts: bool) -> InstrumentedLLMClient:
    client = instrument(inner, module="agent_workflow")
    assert isinstance(client, InstrumentedLLMClient)
    client.store_prompts = store_prompts
    return client


USER = [Message(role="system", content="be brief"), Message(role="user", content="hello there")]


def test_instrument_returns_an_llm_client_that_delegates(
    written: list[TelemetryRecord],
) -> None:
    fake = FakeLLM({"hello": "hi back"})
    client = _instrumented(fake, store_prompts=False)

    result = client.complete(USER, tier="fast", temperature=0.2, max_tokens=64)

    assert isinstance(client, LLMClient)
    assert result.text == "hi back"
    assert len(fake.calls) == 1


def test_one_row_per_model_call_with_usage_and_trace(written: list[TelemetryRecord]) -> None:
    client = _instrumented(FakeLLM({"hello": "hi back"}), store_prompts=False)

    with trace("agent.synthesize") as ctx:
        client.complete(USER, tier="smart", temperature=0.3, max_tokens=128)

    (row,) = _calls(written)
    assert row["trace_id"] == ctx.trace_id
    assert row["span_id"] == ctx.span_id
    assert row["node"] == "agent.synthesize"
    assert row["module"] == "agent_workflow"
    assert row["provider"] == "FakeLLM"
    assert row["model"] == "fake-model:smart"
    assert row["tier"] == "smart"
    assert row["temperature"] == 0.3
    assert row["max_tokens"] == 128
    assert row["input_tokens"] == 4
    assert row["output_tokens"] == 2
    assert row["latency_ms"] >= 0
    assert row["status"] == "ok"
    assert row["error"] is None
    assert len(row["prompt_hash"]) == 64


def test_prompt_text_is_not_stored_unless_enabled(written: list[TelemetryRecord]) -> None:
    client = _instrumented(FakeLLM({"hello": "secret answer"}), store_prompts=False)
    client.complete(USER, tier="fast", temperature=0, max_tokens=16)

    (row,) = _calls(written)
    assert row["prompt_text"] is None
    assert row["response_text"] is None
    assert row["prompt_hash"]
    assert "hello there" not in repr(row)
    assert "secret answer" not in repr(row)


def test_prompt_text_is_stored_when_enabled(written: list[TelemetryRecord]) -> None:
    client = _instrumented(FakeLLM({"hello": "hi back"}), store_prompts=True)
    client.complete(USER, tier="fast", temperature=0, max_tokens=16)

    (row,) = _calls(written)
    assert "hello there" in row["prompt_text"]
    assert row["response_text"] == "hi back"


def test_store_prompts_defaults_to_the_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "knowledge_assistant.telemetry.instrumented._settings_store_prompts", lambda: True
    )

    client = instrument(FakeLLM(), module="m")

    assert isinstance(client, InstrumentedLLMClient)
    assert client.store_prompts is True


def test_same_prompt_gives_the_same_hash(written: list[TelemetryRecord]) -> None:
    client = _instrumented(FakeLLM(), store_prompts=False)
    client.complete(USER, tier="fast", temperature=0, max_tokens=16)
    client.complete(USER, tier="fast", temperature=0, max_tokens=16)
    client.complete(
        [Message(role="user", content="other")], tier="fast", temperature=0, max_tokens=16
    )

    first, second, third = _calls(written)
    assert first["prompt_hash"] == second["prompt_hash"] != third["prompt_hash"]


def test_repair_call_is_recorded_as_a_second_row(written: list[TelemetryRecord]) -> None:
    class InvalidThenValid(FakeLLM):
        def _complete_raw(
            self,
            messages: Sequence[Message],
            *,
            tier: Tier,
            temperature: float,
            max_tokens: int,
            json_schema: dict[str, Any] | None,
        ) -> RawCompletion:
            raw = super()._complete_raw(
                messages,
                tier=tier,
                temperature=temperature,
                max_tokens=max_tokens,
                json_schema=json_schema,
            )
            text = "not json" if len(self.calls) == 1 else Answer(answer="ok").model_dump_json()
            return RawCompletion(text=text, model=raw.model, usage=raw.usage)

    client = _instrumented(InvalidThenValid(), store_prompts=False)

    result = client.complete(
        USER, tier="smart", temperature=0, max_tokens=64, response_model=Answer
    )

    assert result.parsed == Answer(answer="ok")
    rows = _calls(written)
    assert len(rows) == 2
    assert all(r["status"] == "ok" for r in rows)
    assert rows[0]["prompt_hash"] != rows[1]["prompt_hash"]


def test_retries_of_the_wrapped_policy_apply_and_each_attempt_is_recorded(
    written: list[TelemetryRecord],
) -> None:
    class FlakyLLM(FakeLLM):
        def _complete_raw(
            self,
            messages: Sequence[Message],
            *,
            tier: Tier,
            temperature: float,
            max_tokens: int,
            json_schema: dict[str, Any] | None,
        ) -> RawCompletion:
            raw = super()._complete_raw(
                messages,
                tier=tier,
                temperature=temperature,
                max_tokens=max_tokens,
                json_schema=json_schema,
            )
            if len(self.calls) == 1:
                raise LLMTransientError("rate limited")
            return raw

    policy = RetryPolicy(max_attempts=3, base_delay_s=0, max_delay_s=0)
    fake = FlakyLLM(retry_policy=policy)
    client = _instrumented(fake, store_prompts=False)
    vars(client)["_sleep"] = lambda _seconds: None

    result = client.complete(USER, tier="fast", temperature=0, max_tokens=16)

    assert result.text == "This is a fake response."
    assert client.retry_policy is policy
    failed, succeeded = _calls(written)
    assert failed["status"] == "error"
    assert failed["error"].startswith("LLMTransientError")
    assert failed["model"] == "unknown"
    assert succeeded["status"] == "ok"


def test_errors_propagate_to_the_caller_after_recording(written: list[TelemetryRecord]) -> None:
    class Broken(FakeLLM):
        def _complete_raw(self, *args: Any, **kwargs: Any) -> RawCompletion:
            raise ValueError("provider exploded")

    client = _instrumented(Broken(retry_policy=RetryPolicy(max_attempts=1)), store_prompts=False)

    with pytest.raises(ValueError, match="provider exploded"):
        client.complete(USER, tier="fast", temperature=0, max_tokens=16)

    (row,) = _calls(written)
    assert row["status"] == "error"


def test_a_broken_sink_never_breaks_the_llm_call(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken_sink() -> None:
        raise RuntimeError("no sink")

    monkeypatch.setattr("knowledge_assistant.telemetry.api.get_sink", broken_sink)
    client = instrument(FakeLLM({"hello": "hi"}), module="m")

    assert client.complete(USER, tier="fast", temperature=0, max_tokens=8).text == "hi"


def test_instrumenting_twice_does_not_double_count(written: list[TelemetryRecord]) -> None:
    once = instrument(FakeLLM(), module="a")
    twice = instrument(once, module="b")
    twice.complete(USER, tier="fast", temperature=0, max_tokens=8)

    (row,) = _calls(written)
    assert row["module"] == "b"


def test_as_langchain_delegates_and_records_each_call(written: list[TelemetryRecord]) -> None:
    fake = FakeLLM({"hello": "graph reply"})
    client = _instrumented(fake, store_prompts=False)
    chat = client.as_langchain(tier="smart", temperature=0.1)

    with trace("agent.node") as ctx:
        reply = chat.invoke([HumanMessage(content="hello graph")])

    assert reply.content == "graph reply"
    assert len(fake.calls) == 1
    (row,) = _calls(written)
    assert row["trace_id"] == ctx.trace_id
    assert row["tier"] == "smart"
    assert row["temperature"] == 0.1
    assert row["status"] == "ok"
    assert row["prompt_text"] is None


def test_as_langchain_does_not_mutate_the_inner_model() -> None:
    fake = FakeLLM()
    client = _instrumented(fake, store_prompts=False)

    instrumented_chat = client.as_langchain(tier="fast", temperature=0)
    plain_chat = fake.as_langchain(tier="fast", temperature=0)

    assert instrumented_chat.callbacks
    assert not plain_chat.callbacks


def test_langsmith_is_enabled_only_with_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from pydantic import SecretStr

    from knowledge_assistant.telemetry import instrumented

    class FakeSettings:
        langsmith_api_key: SecretStr | None = None

    monkeypatch.setattr(instrumented, "get_settings", lambda: FakeSettings())
    monkeypatch.setattr(instrumented, "_langsmith_checked", False)
    for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGSMITH_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)

    assert instrumented.enable_langsmith_if_configured() is False
    import os

    assert "LANGSMITH_TRACING" not in os.environ

    FakeSettings.langsmith_api_key = SecretStr("ls-test-key")
    assert instrumented.enable_langsmith_if_configured() is True
    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGCHAIN_TRACING_V2"] == "true"
    assert os.environ["LANGSMITH_API_KEY"] == "ls-test-key"  # pragma: allowlist secret
