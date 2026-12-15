"""Retry with exponential backoff and full jitter, bounded by an overall deadline."""

from collections.abc import Callable
from dataclasses import dataclass

from knowledge_assistant.platform.llm.errors import LLMTimeout, LLMTransientError


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay_s: float = 0.5
    max_delay_s: float = 8.0
    deadline_s: float = 120.0  # whole call, all attempts included (LLM_TIMEOUT_S)


def backoff_delay(attempt: int, policy: RetryPolicy, rand: Callable[[], float]) -> float:
    """Full jitter: uniform in [0, min(max_delay, base * 2^(attempt-1))]."""
    cap = min(policy.max_delay_s, policy.base_delay_s * 2.0 ** (attempt - 1))
    return rand() * cap


def call_with_retry[R](
    call: Callable[[], R],
    policy: RetryPolicy,
    *,
    sleep: Callable[[float], None],
    clock: Callable[[], float],
    rand: Callable[[], float],
) -> R:
    """Retry `call` only on LLMTransientError, waiting at least the server's Retry-After.

    Any other exception propagates immediately.
    """
    started = clock()
    attempt = 1
    while True:
        try:
            return call()
        except LLMTransientError as exc:
            if attempt >= policy.max_attempts:
                raise
            delay = max(backoff_delay(attempt, policy, rand), exc.retry_after_s or 0.0)
            if clock() - started + delay > policy.deadline_s:
                raise LLMTimeout(
                    f"gave up after {attempt} attempt(s): "
                    f"{policy.deadline_s:g}s deadline would be exceeded"
                ) from exc
            sleep(delay)
            attempt += 1
