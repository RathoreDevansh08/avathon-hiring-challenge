"""Shared LLMClient behavior (structured-output parsing and repair), exercised via FakeLLM."""

import pytest
from pydantic import BaseModel

from knowledge_assistant.platform.llm import FakeLLM, LLMOutputInvalid, Message

PROMPT = "What is the capital of France?"


class Capital(BaseModel):
    city: str


def _ask(llm: FakeLLM) -> Capital:
    result = llm.complete(
        [Message(role="user", content=PROMPT)],
        tier="smart",
        temperature=0,
        max_tokens=50,
        response_model=Capital,
    )
    assert result.parsed is not None
    return result.parsed


def test_json_wrapped_in_a_markdown_fence_is_parsed() -> None:
    llm = FakeLLM(responses={"capital": '```json\n{"city": "Paris"}\n```'})

    assert _ask(llm) == Capital(city="Paris")


def test_invalid_json_triggers_one_repair_call_that_can_succeed() -> None:
    llm = FakeLLM(
        responses={
            "capital": "The capital is Paris.",
            "did not match the required JSON schema": '{"city": "Paris"}',
        }
    )

    assert _ask(llm) == Capital(city="Paris")
    assert len(llm.calls) == 2
    repair_prompt = llm.calls[1].messages[-1].content
    assert "did not match the required JSON schema" in repair_prompt
    assert '"city"' in repair_prompt  # the schema is included for the model


def test_usage_and_latency_cover_the_repair_call_too() -> None:
    llm = FakeLLM(
        responses={
            "capital": "Paris",
            "did not match the required JSON schema": '{"city": "Paris"}',
        }
    )

    result = llm.complete(
        [Message(role="user", content=PROMPT)],
        tier="fast",
        temperature=0,
        max_tokens=50,
        response_model=Capital,
    )

    first_input = len(PROMPT.split())
    assert result.usage.input_tokens > first_input  # second call re-sends the conversation
    assert result.usage.output_tokens == 1 + 2  # "Paris" + '{"city": "Paris"}'


def test_still_invalid_after_repair_raises_llm_output_invalid() -> None:
    llm = FakeLLM(responses={"capital": "Paris", "did not match": "still not json"})

    with pytest.raises(LLMOutputInvalid):
        _ask(llm)
    assert len(llm.calls) == 2


def test_fake_llm_records_each_call_with_its_parameters() -> None:
    llm = FakeLLM()

    llm.complete(
        [Message(role="system", content="Be brief."), Message(role="user", content="hi")],
        tier="smart",
        temperature=0.3,
        max_tokens=20,
    )

    (call,) = llm.calls
    assert call.tier == "smart"
    assert call.temperature == 0.3
    assert call.max_tokens == 20
    assert call.json_schema is None
    assert [m.role for m in call.messages] == ["system", "user"]


def test_fake_llm_matches_scripted_responses_against_the_last_user_message() -> None:
    llm = FakeLLM(responses={"alpha": "A", "beta": "B"}, default="default")

    result = llm.complete(
        [
            Message(role="user", content="alpha"),
            Message(role="assistant", content="A"),
            Message(role="user", content="now beta"),
        ],
        tier="fast",
        temperature=0,
        max_tokens=5,
    )

    assert result.text == "B"
