"""Process-wide buffered event sink.

`emit` only appends to a bounded in-memory deque, so the request path never waits on the
database. A daemon thread drains the buffer in batches every `flush_interval_s` or as soon as
`batch_size` events are waiting. Nothing in here ever raises into a caller: write failures put
the batch back, are logged at most once per `warn_interval_s`, and are retried on the next cycle.
"""

import atexit
import threading
import time
from collections import deque
from collections.abc import Callable

import structlog

from knowledge_assistant.telemetry.records import BatchRejected, TelemetryRecord, Writer
from knowledge_assistant.telemetry.repository import PostgresWriter

MAX_BUFFER = 10_000
BATCH_SIZE = 100
FLUSH_INTERVAL_S = 2.0
WARN_INTERVAL_S = 60.0
EXIT_FLUSH_TIMEOUT_S = 5.0

_log = structlog.get_logger(__name__)


class TelemetrySink:
    def __init__(
        self,
        writer: Writer,
        *,
        max_buffer: int = MAX_BUFFER,
        batch_size: int = BATCH_SIZE,
        flush_interval_s: float = FLUSH_INTERVAL_S,
        warn_interval_s: float = WARN_INTERVAL_S,
        clock: Callable[[], float] = time.monotonic,
        background: bool = True,
    ) -> None:
        self._writer = writer
        self._max_buffer = max_buffer
        self._batch_size = batch_size
        self._flush_interval_s = flush_interval_s
        self._warn_interval_s = warn_interval_s
        self._clock = clock
        self._background = background

        self._buffer: deque[TelemetryRecord] = deque()
        self._buffer_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._wake = threading.Event()
        self._stopped = threading.Event()
        self._thread: threading.Thread | None = None
        self._dropped_events = 0
        self._dropped_logged = 0
        self._rejected_events = 0
        self._last_warning_at: float | None = None

    @property
    def dropped_events(self) -> int:
        return self._dropped_events

    @property
    def rejected_events(self) -> int:
        return self._rejected_events

    @property
    def pending(self) -> int:
        with self._buffer_lock:
            return len(self._buffer)

    def emit(self, record: TelemetryRecord) -> None:
        """Buffer one record. O(1), never blocks on I/O, never raises."""
        try:
            with self._buffer_lock:
                self._append_bounded(record)
                full_batch = len(self._buffer) >= self._batch_size
            if self._background:
                self._ensure_thread()
                if full_batch:
                    self._wake.set()
        except Exception:
            _log.exception("telemetry_emit_failed")

    def flush(self, timeout_s: float = 5.0) -> bool:
        """Write everything buffered so far. True if the buffer was emptied within the timeout."""
        try:
            deadline = time.monotonic() + max(timeout_s, 0.0)
            if not self._write_lock.acquire(timeout=max(timeout_s, 0.0)):
                return False
            try:
                return self._drain(deadline)
            finally:
                self._write_lock.release()
        except Exception:
            _log.exception("telemetry_flush_failed")
            return False

    def close(self, timeout_s: float = EXIT_FLUSH_TIMEOUT_S) -> None:
        """Stop the background thread and flush what is left (used at process exit)."""
        self._stopped.set()
        self._wake.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout_s)
        self.flush(timeout_s)

    def _append_bounded(self, record: TelemetryRecord) -> None:
        """Caller holds `_buffer_lock`. Drops the oldest event when the buffer is full."""
        if len(self._buffer) >= self._max_buffer:
            self._buffer.popleft()
            self._dropped_events += 1
        self._buffer.append(record)

    def _ensure_thread(self) -> None:
        if self._thread is not None or self._stopped.is_set():
            return
        with self._buffer_lock:
            if self._thread is not None:
                return
            self._thread = threading.Thread(target=self._run, name="telemetry-sink", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stopped.is_set():
            self._wake.wait(self._flush_interval_s)
            self._wake.clear()
            if self._stopped.is_set():
                return
            with self._write_lock:
                self._drain(deadline=None)

    def _drain(self, deadline: float | None) -> bool:
        """Caller holds `_write_lock`. Write batches until empty, a failure, or the deadline."""
        self._report_dropped()
        while True:
            with self._buffer_lock:
                if not self._buffer:
                    return True
                batch = [
                    self._buffer.popleft() for _ in range(min(self._batch_size, len(self._buffer)))
                ]
            try:
                self._writer(batch)
            except BatchRejected as exc:
                self._rejected_events += len(batch)
                _log.error("telemetry_batch_rejected", events=len(batch), error=str(exc)[:300])
            except Exception as exc:
                self._requeue(batch)
                self._warn_write_failed(exc)
                return False
            if deadline is not None and time.monotonic() >= deadline:
                return self.pending == 0

    def _requeue(self, batch: list[TelemetryRecord]) -> None:
        """Put a failed batch back at the front, keeping the bound (newer events win)."""
        with self._buffer_lock:
            for record in reversed(batch):
                if len(self._buffer) >= self._max_buffer:
                    self._dropped_events += 1
                    continue
                self._buffer.appendleft(record)

    def _warn_write_failed(self, exc: Exception) -> None:
        now = self._clock()
        if (
            self._last_warning_at is not None
            and now - self._last_warning_at < self._warn_interval_s
        ):
            return
        self._last_warning_at = now
        _log.warning(
            "telemetry_write_failed",
            error=type(exc).__name__,
            detail=str(exc)[:300],
            pending=self.pending,
        )

    def _report_dropped(self) -> None:
        dropped = self._dropped_events
        if dropped > self._dropped_logged:
            _log.warning(
                "telemetry_events_dropped",
                dropped_events=dropped,
                newly_dropped=dropped - self._dropped_logged,
            )
            self._dropped_logged = dropped


_sink: TelemetrySink | None = None
_sink_lock = threading.Lock()


def get_sink() -> TelemetrySink:
    """The process-wide sink, created on first use and flushed at process exit."""
    global _sink
    with _sink_lock:
        if _sink is None:
            _sink = TelemetrySink(PostgresWriter())
            atexit.register(_sink.close)
        return _sink


def set_sink(sink: TelemetrySink | None) -> TelemetrySink | None:
    """Replace the process-wide sink (tests, composition root). Returns the previous one.

    The caller owns the lifecycle of a sink it installs (call `close()` when done).
    """
    global _sink
    with _sink_lock:
        previous, _sink = _sink, sink
        return previous
