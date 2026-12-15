"""Retry policy: backoff with jitter on transient errors, overall deadline. No real waiting."""

import pytest

from knowledge_assistant.platform.llm import (
    LLMOutputInvalid,
    LLMTimeout,
    LLMTransientError,
    RetryPolicy,
    backoff_delay,
    call_with_retry,
)


class FakeClock:
    """Time advances only through `sleep` or explicit `advance`."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeTransport:
    """Each call pops the next scripted outcome: an exception to raise or a value to return."""

    def __init__(self, *outcomes: Exception | str, clock: FakeClock, call_duration_s: float = 0):
        self._outcomes = list(outcomes)
        self._clock = clock
        self._call_duration_s = call_duration_s
        self.calls = 0

    def __call__(self) -> str:
        self.calls += 1
        self._clock.advance(self._call_duration_s)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


POLICY = RetryPolicy(max_attempts=3, base_delay_s=0.5, max_delay_s=8.0, deadline_s=120.0)


def _retry(transport: FakeTransport, clock: FakeClock, policy: RetryPolicy = POLICY) -> str:
    return call_with_retry(transport, policy, sleep=clock.sleep, clock=clock, rand=lambda: 1.0)


def test_succeeds_after_two_transient_failures_with_growing_backoff() -> None:
    clock = FakeClock()
    transport = FakeTransport(LLMTransientError("503"), LLMTransientError("429"), "ok", clock=clock)

    assert _retry(transport, clock) == "ok"
    assert transport.calls == 3
    assert clock.sleeps == [0.5, 1.0]


def test_gives_up_after_max_attempts_and_reraises_the_last_transient_error() -> None:
    clock = FakeClock()
    transport = FakeTransport(
        LLMTransientError("503 #1"),
        LLMTransientError("503 #2"),
        LLMTransientError("503 #3"),
        clock=clock,
    )

    with pytest.raises(LLMTransientError, match="503 #3"):
        _retry(transport, clock)
    assert transport.calls == 3
    assert len(clock.sleeps) == 2


@pytest.mark.parametrize(
    "error", [LLMOutputInvalid("bad schema"), ValueError("400 bad request"), LLMTimeout("slow")]
)
def test_non_retryable_errors_propagate_immediately(error: Exception) -> None:
    clock = FakeClock()
    transport = FakeTransport(error, clock=clock)

    with pytest.raises(type(error)):
        _retry(transport, clock)
    assert transport.calls == 1
    assert clock.sleeps == []


def test_raises_llm_timeout_when_the_next_wait_would_pass_the_deadline() -> None:
    clock = FakeClock()
    policy = RetryPolicy(max_attempts=3, base_delay_s=0.5, max_delay_s=8.0, deadline_s=1.0)
    transport = FakeTransport(LLMTransientError("503"), "ok", clock=clock, call_duration_s=0.8)

    with pytest.raises(LLMTimeout, match="1s deadline") as raised:
        _retry(transport, clock, policy)

    assert isinstance(raised.value.__cause__, LLMTransientError)
    assert transport.calls == 1
    assert clock.sleeps == []


def test_waits_at_least_the_servers_retry_after() -> None:
    clock = FakeClock()
    transport = FakeTransport(LLMTransientError("429", retry_after_s=7.0), "ok", clock=clock)

    assert _retry(transport, clock) == "ok"
    assert clock.sleeps == [7.0]


def test_retry_after_beyond_the_deadline_raises_llm_timeout_without_waiting() -> None:
    clock = FakeClock()
    policy = RetryPolicy(max_attempts=3, base_delay_s=0.5, max_delay_s=8.0, deadline_s=10.0)
    transport = FakeTransport(LLMTransientError("429", retry_after_s=60.0), "ok", clock=clock)

    with pytest.raises(LLMTimeout):
        _retry(transport, clock, policy)
    assert clock.sleeps == []


def test_backoff_is_full_jitter_under_an_exponential_cap() -> None:
    assert backoff_delay(1, POLICY, rand=lambda: 1.0) == 0.5
    assert backoff_delay(3, POLICY, rand=lambda: 1.0) == 2.0
    assert backoff_delay(3, POLICY, rand=lambda: 0.25) == 0.5
    assert backoff_delay(10, POLICY, rand=lambda: 1.0) == POLICY.max_delay_s
