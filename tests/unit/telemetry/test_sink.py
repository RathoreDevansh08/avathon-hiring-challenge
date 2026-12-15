import threading
import time
from collections.abc import Sequence

import pytest
from structlog.testing import capture_logs

from knowledge_assistant.telemetry.records import BatchRejected, TelemetryRecord
from knowledge_assistant.telemetry.sink import TelemetrySink


class RecordingWriter:
    """Fake writer: keeps every batch it receives; can be told to fail."""

    def __init__(self) -> None:
        self.batches: list[list[TelemetryRecord]] = []
        self.fail_with: Exception | None = None

    def __call__(self, batch: Sequence[TelemetryRecord]) -> None:
        if self.fail_with is not None:
            raise self.fail_with
        self.batches.append(list(batch))

    @property
    def records(self) -> list[TelemetryRecord]:
        return [record for batch in self.batches for record in batch]


@pytest.fixture
def writer() -> RecordingWriter:
    return RecordingWriter()


def _record(n: int) -> TelemetryRecord:
    return TelemetryRecord("feedback", {"n": n})


def _numbers(records: Sequence[TelemetryRecord]) -> list[object]:
    return [r.values["n"] for r in records]


def test_emit_only_buffers_until_flushed(writer: RecordingWriter) -> None:
    sink = TelemetrySink(writer, background=False)
    for n in range(3):
        sink.emit(_record(n))

    assert writer.batches == []
    assert sink.pending == 3

    assert sink.flush() is True
    assert _numbers(writer.records) == [0, 1, 2]
    assert sink.pending == 0


def test_flush_writes_in_batches_of_batch_size(writer: RecordingWriter) -> None:
    sink = TelemetrySink(writer, batch_size=100, background=False)
    for n in range(250):
        sink.emit(_record(n))

    sink.flush()

    assert [len(b) for b in writer.batches] == [100, 100, 50]
    assert _numbers(writer.records) == list(range(250))


def test_full_buffer_drops_oldest_and_counts(writer: RecordingWriter) -> None:
    sink = TelemetrySink(writer, max_buffer=5, background=False)
    for n in range(8):
        sink.emit(_record(n))

    assert sink.dropped_events == 3
    assert sink.pending == 5
    with capture_logs() as logs:
        sink.flush()

    assert _numbers(writer.records) == [3, 4, 5, 6, 7]
    dropped_logs = [e for e in logs if e["event"] == "telemetry_events_dropped"]
    assert dropped_logs and dropped_logs[0]["dropped_events"] == 3


def test_default_bound_is_ten_thousand(writer: RecordingWriter) -> None:
    sink = TelemetrySink(writer, background=False)
    for n in range(10_005):
        sink.emit(_record(n))

    assert sink.pending == 10_000
    assert sink.dropped_events == 5


def test_write_failure_never_raises_and_keeps_events(writer: RecordingWriter) -> None:
    sink = TelemetrySink(writer, background=False)
    writer.fail_with = ConnectionError("postgres is down")
    for n in range(3):
        sink.emit(_record(n))

    assert sink.flush(timeout_s=0.5) is False
    assert sink.pending == 3

    writer.fail_with = None
    assert sink.flush() is True
    assert _numbers(writer.records) == [0, 1, 2]


def test_write_failure_is_logged_at_most_once_per_minute(writer: RecordingWriter) -> None:
    now = [1000.0]
    sink = TelemetrySink(writer, background=False, clock=lambda: now[0])
    writer.fail_with = ConnectionError("postgres is down")
    sink.emit(_record(1))

    with capture_logs() as logs:
        sink.flush(timeout_s=0.1)
        now[0] += 30
        sink.flush(timeout_s=0.1)
        now[0] += 31
        sink.flush(timeout_s=0.1)

    warnings = [e for e in logs if e["event"] == "telemetry_write_failed"]
    assert len(warnings) == 2
    assert warnings[0]["error"] == "ConnectionError"


def test_requeue_after_failure_respects_the_bound(writer: RecordingWriter) -> None:
    sink = TelemetrySink(writer, max_buffer=4, batch_size=4, background=False)
    for n in range(4):
        sink.emit(_record(n))

    class FillThenFail:
        def __call__(self, batch: Sequence[TelemetryRecord]) -> None:
            for n in range(10, 13):
                sink.emit(_record(n))
            raise ConnectionError("down")

    vars(sink)["_writer"] = FillThenFail()
    sink.flush(timeout_s=0.1)

    assert sink.pending == 4
    assert sink.dropped_events == 3


def test_rejected_batches_are_dropped_not_retried(writer: RecordingWriter) -> None:
    sink = TelemetrySink(writer, background=False)
    writer.fail_with = BatchRejected("bad row")
    sink.emit(_record(1))

    assert sink.flush() is True
    assert sink.pending == 0
    assert sink.rejected_events == 1


def test_emit_never_raises_even_if_internals_break(writer: RecordingWriter) -> None:
    sink = TelemetrySink(writer, background=False)

    class Broken:
        def __len__(self) -> int:
            raise RuntimeError("broken deque")

    vars(sink)["_buffer"] = Broken()
    sink.emit(_record(1))


def test_background_thread_flushes_when_a_batch_fills(writer: RecordingWriter) -> None:
    sink = TelemetrySink(writer, batch_size=10, flush_interval_s=60, background=True)
    try:
        for n in range(10):
            sink.emit(_record(n))
        deadline = time.monotonic() + 5
        while not writer.batches and time.monotonic() < deadline:
            time.sleep(0.01)

        assert _numbers(writer.records) == list(range(10))
    finally:
        sink.close(timeout_s=1)


def test_background_thread_flushes_on_the_interval(writer: RecordingWriter) -> None:
    sink = TelemetrySink(writer, batch_size=100, flush_interval_s=0.05, background=True)
    try:
        sink.emit(_record(1))
        deadline = time.monotonic() + 5
        while not writer.batches and time.monotonic() < deadline:
            time.sleep(0.01)

        assert _numbers(writer.records) == [1]
    finally:
        sink.close(timeout_s=1)


def test_background_thread_is_a_daemon(writer: RecordingWriter) -> None:
    sink = TelemetrySink(writer, flush_interval_s=60, background=True)
    try:
        sink.emit(_record(1))
        threads = [t for t in threading.enumerate() if t.name == "telemetry-sink"]
        assert threads and all(t.daemon for t in threads)
    finally:
        sink.close(timeout_s=1)


def test_close_flushes_remaining_events(writer: RecordingWriter) -> None:
    sink = TelemetrySink(writer, flush_interval_s=60, background=True)
    sink.emit(_record(1))
    sink.close(timeout_s=1)

    assert _numbers(writer.records) == [1]


def test_flush_times_out_while_another_flush_holds_the_writer() -> None:
    release = threading.Event()
    entered = threading.Event()

    def slow_writer(batch: Sequence[TelemetryRecord]) -> None:
        entered.set()
        release.wait(5)

    sink = TelemetrySink(slow_writer, background=False)
    sink.emit(_record(1))
    worker = threading.Thread(target=sink.flush)
    worker.start()
    try:
        assert entered.wait(5)
        started = time.monotonic()
        assert sink.flush(timeout_s=0.1) is False
        assert time.monotonic() - started < 2
    finally:
        release.set()
        worker.join(5)


@pytest.mark.parametrize("events", [1_000])
def test_emit_overhead_p95_under_two_ms(writer: RecordingWriter, events: int) -> None:
    sink = TelemetrySink(writer, background=False)
    durations: list[float] = []
    for n in range(events):
        started = time.perf_counter()
        sink.emit(_record(n))
        durations.append((time.perf_counter() - started) * 1000)

    durations.sort()
    assert durations[int(len(durations) * 0.95)] < 2.0
