import asyncio
import json
import logging

import pytest
import structlog

from knowledge_assistant.telemetry import configure_logging, current_trace_id, trace, traced
from knowledge_assistant.telemetry.context import current_span


def test_no_trace_is_active_by_default() -> None:
    assert current_trace_id() is None


def test_nested_spans_share_the_trace_and_point_at_their_parent() -> None:
    with trace("agent.run", user_id="u1") as root:
        root_span = current_span()
        with trace("retrieval.search") as child:
            child_span = current_span()

            assert child.trace_id == root.trace_id
            assert child.span_id != root.span_id
            assert child_span is not None and root_span is not None
            assert child_span.parent_span_id == root.span_id
            assert child_span.user_id == "u1"
            assert child_span.module == "retrieval"
            assert current_trace_id() == root.trace_id
        assert current_span() == root_span
    assert current_trace_id() is None


def test_separate_root_traces_get_distinct_ids() -> None:
    with trace("search") as first:
        pass
    with trace("search") as second:
        pass

    assert first.trace_id != second.trace_id


def test_span_is_closed_when_the_block_raises() -> None:
    with pytest.raises(ValueError, match="boom"), trace("agent.run"):
        raise ValueError("boom")

    assert current_trace_id() is None


def test_traced_runs_the_function_inside_a_span() -> None:
    seen: list[object] = []

    @traced("retrieval.search")
    def search(query: str) -> str:
        span = current_span()
        seen.append(span.name if span else None)
        return query.upper()

    assert search("hello") == "HELLO"
    assert seen == ["retrieval.search"]
    assert search.__name__ == "search"


def test_traced_supports_coroutines() -> None:
    @traced("agent.node")
    async def node() -> str | None:
        span = current_span()
        return span.name if span else None

    assert asyncio.run(node()) == "agent.node"


def test_traced_child_inherits_the_callers_trace() -> None:
    @traced("retrieval.search")
    def search() -> object:
        return current_trace_id()

    with trace("agent.run") as root:
        assert search() == root.trace_id


def test_log_lines_are_json_with_trace_fields(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO")
    try:
        with trace("retrieval.search", user_id="u7") as ctx:
            structlog.get_logger("test").info("searched", hits=3)
            logging.getLogger("stdlib.test").warning("plain stdlib line")
        structlog.get_logger("test").info("outside")

        lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line]
        searched, stdlib_line, outside = lines[-3:]

        assert searched["event"] == "searched"
        assert searched["hits"] == 3
        assert searched["trace_id"] == str(ctx.trace_id)
        assert searched["span_id"] == str(ctx.span_id)
        assert searched["user_id"] == "u7"
        assert searched["module"] == "retrieval"
        assert stdlib_line["trace_id"] == str(ctx.trace_id)
        assert stdlib_line["level"] == "warning"
        assert outside["trace_id"] is None
        assert "module" in outside
    finally:
        structlog.reset_defaults()
        root = logging.getLogger()
        for handler in list(root.handlers):
            if getattr(handler, "_knowledge_assistant_telemetry", False):
                root.removeHandler(handler)


def test_configure_logging_is_idempotent() -> None:
    configure_logging("DEBUG")
    configure_logging("INFO")
    try:
        ours = [
            h
            for h in logging.getLogger().handlers
            if getattr(h, "_knowledge_assistant_telemetry", False)
        ]
        assert len(ours) == 1
        assert logging.getLogger().level == logging.INFO
    finally:
        structlog.reset_defaults()
        for handler in ours:
            logging.getLogger().removeHandler(handler)
