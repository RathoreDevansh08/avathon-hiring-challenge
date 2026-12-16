import pytest

from knowledge_assistant.platform import Settings, get_llm, get_settings
from knowledge_assistant.platform.llm import FakeLLM, UnknownProviderError, create_llm


@pytest.fixture(autouse=True)
def _neo4j_password(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEO4J_PASSWORD", "unused")


def _settings(provider: str) -> Settings:
    return Settings(_env_file=None, llm_provider=provider)


def test_fake_provider_creates_a_fake_llm() -> None:
    assert isinstance(create_llm(_settings("fake")), FakeLLM)


def test_retry_deadline_comes_from_llm_timeout_s(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_TIMEOUT_S", "42")

    assert create_llm(_settings("fake")).retry_policy.deadline_s == 42


def test_unknown_provider_error_lists_the_valid_providers() -> None:
    with pytest.raises(UnknownProviderError, match=r"'nope'.*fake"):
        create_llm(_settings("nope"))


def test_get_llm_uses_llm_provider_from_settings_and_is_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    get_settings.cache_clear()
    get_llm.cache_clear()
    try:
        llm = get_llm()

        assert isinstance(llm, FakeLLM)
        assert get_llm() is llm
    finally:
        get_llm.cache_clear()
        get_settings.cache_clear()


def test_retry_attempts_come_from_llm_max_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "20")

    assert create_llm(_settings("fake")).retry_policy.max_attempts == 20
