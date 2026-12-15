import pytest
from pydantic import ValidationError

from knowledge_assistant.platform import Settings, get_settings

REQUIRED_ENV = {"NEO4J_PASSWORD": "test-neo4j-password"}


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """Remove every settings variable from the process env so tests see only what they set."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    for name, value in REQUIRED_ENV.items():
        monkeypatch.setenv(name, value)
    return monkeypatch


def test_defaults_match_spec_for_local_development(clean_env: pytest.MonkeyPatch) -> None:
    settings = Settings(_env_file=None)

    assert settings.database_url.get_secret_value() == (
        "postgresql+psycopg://ka:ka@localhost:5433/ka"
    )
    assert settings.neo4j_uri == "bolt://localhost:7687"
    assert settings.llm_provider == "ollama"
    assert settings.ollama_base_url == "http://localhost:11434"
    assert settings.ollama_model_smart == "qwen2.5:7b-instruct"
    assert settings.ollama_model_fast == "llama3.2:3b"
    assert settings.llm_base_url == "https://api.groq.com/openai/v1"
    assert settings.llm_model_smart == "llama-3.3-70b-versatile"
    assert settings.llm_model_fast == "llama-3.1-8b-instant"
    assert settings.llm_timeout_s == 120
    assert settings.embedding_model == "BAAI/bge-small-en-v1.5"
    assert settings.embedding_dim == 384
    assert settings.telemetry_store_prompts is False
    assert settings.llm_api_key is None
    assert settings.langsmith_api_key is None


def test_environment_variables_override_defaults(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("LLM_PROVIDER", "fake")
    clean_env.setenv("EMBEDDING_DIM", "768")
    clean_env.setenv("TELEMETRY_STORE_PROMPTS", "true")

    settings = Settings(_env_file=None)

    assert settings.llm_provider == "fake"
    assert settings.embedding_dim == 768
    assert settings.telemetry_store_prompts is True


def test_secrets_are_not_exposed_in_repr(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("LLM_API_KEY", "sk-very-secret")

    rendered = repr(Settings(_env_file=None))

    assert "test-neo4j-password" not in rendered
    assert "sk-very-secret" not in rendered
    assert "ka:ka" not in rendered


def test_invalid_embedding_dim_is_rejected(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("EMBEDDING_DIM", "abc")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_non_positive_timeout_is_rejected(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("LLM_TIMEOUT_S", "0")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_neo4j_password_is_required(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.delenv("NEO4J_PASSWORD")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_get_settings_is_cached(clean_env: pytest.MonkeyPatch) -> None:
    # Process env wins over any developer .env, so this test never depends on local config.
    clean_env.setenv("LLM_PROVIDER", "ollama")
    get_settings.cache_clear()

    first = get_settings()
    clean_env.setenv("LLM_PROVIDER", "fake")
    second = get_settings()

    assert first is second
    assert second.llm_provider == "ollama"
    get_settings.cache_clear()
