"""Every telemetry unit test runs against an in-memory sink: no thread, no database."""

from collections.abc import Iterator

import pytest

from knowledge_assistant.telemetry.records import TelemetryRecord
from knowledge_assistant.telemetry.sink import TelemetrySink, set_sink


@pytest.fixture
def written() -> list[TelemetryRecord]:
    """Records the in-memory sink has 'written' (populated on `memory_sink.flush()`)."""
    return []


@pytest.fixture(autouse=True)
def memory_sink(written: list[TelemetryRecord]) -> Iterator[TelemetrySink]:
    sink = TelemetrySink(written.extend, background=False)
    previous = set_sink(sink)
    try:
        yield sink
    finally:
        set_sink(previous)
