from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pytest

from knowledge_assistant.telemetry.context import Span
from knowledge_assistant.telemetry.service import (
    ERROR_TEXT_LIMIT,
    LLMCallFacts,
    error_text,
    feedback_record,
    jsonable,
    llm_call_record,
    prompt_hash,
)

NOW = datetime(2026, 12, 15, tzinfo=UTC)


def _facts(error: str | None = None) -> LLMCallFacts:
    return LLMCallFacts(
        module="m",
        provider="p",
        model="x",
        tier="fast",
        temperature=0.0,
        max_tokens=8,
        input_tokens=1,
        output_tokens=2,
        latency_ms=3.0,
        prompt_hash="h",
        prompt_text="secret prompt",
        response_text="secret reply",
        error=error,
    )


def test_jsonable_stringifies_unknown_types() -> None:
    assert jsonable({"when": NOW, "n": 1}) == {"when": str(NOW), "n": 1}


def test_prompt_hash_is_stable_and_schema_sensitive() -> None:
    messages = [("user", "hi")]

    assert prompt_hash(messages, None) == prompt_hash(list(messages), None)
    assert prompt_hash(messages, None) != prompt_hash(messages, {"type": "object"})
    assert prompt_hash(messages, None) != prompt_hash([("system", "hi")], None)


def test_llm_call_record_drops_text_unless_storing() -> None:
    hidden = llm_call_record(_facts(), span=None, store_prompts=False, created_at=NOW).values
    kept = llm_call_record(_facts(), span=None, store_prompts=True, created_at=NOW).values

    assert hidden["prompt_text"] is None and hidden["response_text"] is None
    assert hidden["prompt_hash"] == "h"
    assert kept["prompt_text"] == "secret prompt"
    assert kept["response_text"] == "secret reply"


def test_llm_call_record_takes_ids_and_node_from_the_span() -> None:
    span = Span(uuid4(), uuid4(), None, "agent.verify", None, None)

    values = llm_call_record(
        _facts(error="Boom: x"), span=span, store_prompts=False, created_at=NOW
    ).values

    assert values["trace_id"] == span.trace_id
    assert values["span_id"] == span.span_id
    assert values["node"] == "agent.verify"
    assert values["status"] == "error"


def test_error_text_is_truncated() -> None:
    text = error_text(ValueError("x" * 2000))

    assert text.startswith("ValueError: ")
    assert len(text) == ERROR_TEXT_LIMIT


def test_feedback_rating_must_be_plus_or_minus_one() -> None:
    zero: Any = 0
    with pytest.raises(ValueError, match="rating"):
        feedback_record(uuid4(), "u", zero, "", created_at=NOW)
