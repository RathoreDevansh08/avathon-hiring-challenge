"""The unit that flows from recorders through the sink to the writer."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

TableName = Literal["traces", "llm_calls", "retrieval_events", "agent_steps", "feedback"]


@dataclass(frozen=True)
class TelemetryRecord:
    """One row destined for `telemetry.<table>`."""

    table: TableName
    values: Mapping[str, Any]


Writer = Callable[[Sequence[TelemetryRecord]], None]
"""Persists a batch atomically, or raises. The default writes to Postgres (`repository.py`).

Raise `BatchRejected` when retrying can never succeed (bad data), so the sink drops the batch
instead of retrying it forever. Any other exception is treated as transient (DB down).
"""


class BatchRejected(Exception):
    """The writer refused the batch for a reason a retry won't fix."""
