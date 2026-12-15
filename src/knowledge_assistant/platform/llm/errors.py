"""LLM error hierarchy. Providers map their transport errors onto these."""


class LLMError(Exception):
    """Base class for LLM failures."""


class LLMConfigurationError(LLMError):
    """The provider is misconfigured (missing/invalid API key, unknown endpoint). Never retried."""


class LLMOutputInvalid(LLMError):
    """The model's reply did not match the requested schema, even after one repair attempt."""


class LLMTransientError(LLMError):
    """A temporary provider failure (HTTP 429, 5xx, connection refused). Safe to retry.

    `retry_after_s` carries the server's `Retry-After` hint when it sent one.
    """

    def __init__(self, message: str, *, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


class LLMTimeout(LLMError):
    """The call (including retries) did not finish within `LLM_TIMEOUT_S`. Never retried."""
