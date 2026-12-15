"""LLM error hierarchy. Providers map their transport errors onto these."""


class LLMError(Exception):
    """Base class for LLM failures."""


class LLMOutputInvalid(LLMError):
    """The model's reply did not match the requested schema, even after one repair attempt."""


class LLMTransientError(LLMError):
    """A temporary provider failure (HTTP 429, 5xx, connection refused). Safe to retry."""


class LLMTimeout(LLMError):
    """The call (including retries) did not finish within `LLM_TIMEOUT_S`. Never retried."""
