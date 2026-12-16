from datetime import UTC, datetime, timedelta

import pytest

from knowledge_assistant.identity.passwords import (
    LOCKOUT_DURATION,
    MAX_FAILED_ATTEMPTS,
    MIN_PASSWORD_LENGTH,
    PasswordHashing,
    PasswordPolicyError,
    after_failure,
    after_success,
    check_password_policy,
    is_locked,
)

T0 = datetime(2026, 3, 1, 9, 0, tzinfo=UTC)
SAMPLE_TEXT = "correct horse battery"


@pytest.fixture(scope="module")
def hashing() -> PasswordHashing:
    return PasswordHashing()


def test_hash_is_argon2id_and_never_contains_the_password(hashing: PasswordHashing) -> None:
    password_hash = hashing.hash(SAMPLE_TEXT)

    assert password_hash.startswith("$argon2id$")
    assert SAMPLE_TEXT not in password_hash


def test_hashes_are_salted(hashing: PasswordHashing) -> None:
    assert hashing.hash(SAMPLE_TEXT) != hashing.hash(SAMPLE_TEXT)


def test_verify_accepts_the_right_password_only(hashing: PasswordHashing) -> None:
    password_hash = hashing.hash(SAMPLE_TEXT)

    assert hashing.verify(password_hash, SAMPLE_TEXT)
    assert not hashing.verify(password_hash, SAMPLE_TEXT + "x")


def test_verify_returns_false_for_a_malformed_hash(hashing: PasswordHashing) -> None:
    assert not hashing.verify("not-an-argon2-hash", SAMPLE_TEXT)


def test_fresh_hash_does_not_need_rehash(hashing: PasswordHashing) -> None:
    assert not hashing.needs_rehash(hashing.hash(SAMPLE_TEXT))


def test_verify_dummy_does_not_raise(hashing: PasswordHashing) -> None:
    hashing.verify_dummy(SAMPLE_TEXT)
    hashing.verify_dummy("anything else")


@pytest.mark.parametrize("length", [0, 1, MIN_PASSWORD_LENGTH - 1])
def test_policy_rejects_short_passwords(length: int) -> None:
    with pytest.raises(PasswordPolicyError, match="at least 12"):
        check_password_policy("x" * length)


@pytest.mark.parametrize("length", [MIN_PASSWORD_LENGTH, 64])
def test_policy_accepts_long_enough_passwords(length: int) -> None:
    check_password_policy("x" * length)


def test_policy_error_does_not_echo_the_password() -> None:
    with pytest.raises(PasswordPolicyError) as excinfo:
        check_password_policy("tooshort123")

    assert "tooshort123" not in str(excinfo.value)


def test_failures_below_the_threshold_only_count() -> None:
    state = after_failure(0, T0)

    assert state.failed_attempts == 1
    assert state.locked_until is None


def test_fifth_consecutive_failure_locks_for_fifteen_minutes() -> None:
    attempts = 0
    for _ in range(MAX_FAILED_ATTEMPTS - 1):
        state = after_failure(attempts, T0)
        attempts = state.failed_attempts
        assert state.locked_until is None

    locked = after_failure(attempts, T0)

    assert locked.locked_until == T0 + timedelta(minutes=15)
    assert locked.failed_attempts == 0  # fresh attempts once the lock expires


def test_lock_holds_until_it_expires() -> None:
    locked_until = T0 + LOCKOUT_DURATION

    assert is_locked(locked_until, T0)
    assert is_locked(locked_until, locked_until - timedelta(seconds=1))
    assert not is_locked(locked_until, locked_until)
    assert not is_locked(None, T0)


def test_success_resets_the_counter_and_the_lock() -> None:
    state = after_success()

    assert state.failed_attempts == 0
    assert state.locked_until is None
