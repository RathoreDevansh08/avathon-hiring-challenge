"""Password hashing (argon2id via argon2-cffi), password policy and the lockout rule.

No I/O here: everything is pure or wraps the argon2 library, so it is unit-testable.
"""

import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

MIN_PASSWORD_LENGTH = 12
MAX_FAILED_ATTEMPTS = 5
LOCKOUT_DURATION = timedelta(minutes=15)


class PasswordPolicyError(ValueError):
    """A password given at user creation does not meet the policy."""


def check_password_policy(password: str) -> None:
    """Enforced when users are created (not at login, so policy changes don't lock people out)."""
    if len(password) < MIN_PASSWORD_LENGTH:
        raise PasswordPolicyError(
            f"Password must be at least {MIN_PASSWORD_LENGTH} characters long."
        )


class PasswordHashing:
    """argon2id with the library defaults, plus a dummy hash for timing equalization."""

    def __init__(self, hasher: PasswordHasher | None = None) -> None:
        self._hasher = hasher or PasswordHasher()  # argon2-cffi default type is argon2id
        self._dummy_hash: str | None = None

    def hash(self, password: str) -> str:
        return self._hasher.hash(password)

    def verify(self, password_hash: str, password: str) -> bool:
        """True iff `password` matches. Never raises for a mismatch or a malformed hash."""
        try:
            return self._hasher.verify(password_hash, password)
        except (VerifyMismatchError, VerificationError, InvalidHashError):
            return False

    def needs_rehash(self, password_hash: str) -> bool:
        return self._hasher.check_needs_rehash(password_hash)

    def verify_dummy(self, password: str) -> None:
        """Spend the same work as a real verification, for unknown users (timing equalization)."""
        if self._dummy_hash is None:
            self._dummy_hash = self._hasher.hash(secrets.token_urlsafe(32))
        self.verify(self._dummy_hash, password)


@dataclass(frozen=True)
class LockoutState:
    failed_attempts: int
    locked_until: datetime | None


def is_locked(locked_until: datetime | None, now: datetime) -> bool:
    return locked_until is not None and locked_until > now


def after_failure(failed_attempts: int, now: datetime) -> LockoutState:
    """Count one more consecutive failure; the 5th locks the account for 15 min.

    The counter restarts at zero when the lock is set, so a user gets a fresh 5 attempts
    once the lock expires.
    """
    attempts = failed_attempts + 1
    if attempts >= MAX_FAILED_ATTEMPTS:
        return LockoutState(failed_attempts=0, locked_until=now + LOCKOUT_DURATION)
    return LockoutState(failed_attempts=attempts, locked_until=None)


def after_success() -> LockoutState:
    return LockoutState(failed_attempts=0, locked_until=None)
