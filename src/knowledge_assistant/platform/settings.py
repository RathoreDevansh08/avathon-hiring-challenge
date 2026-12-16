"""Typed application settings. The only place in the codebase that reads environment variables."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    # Postgres (compose publishes it on host port 5433)
    database_url: SecretStr = SecretStr("postgresql+psycopg://ka:ka@localhost:5433/ka")

    # Neo4j
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: SecretStr

    # LLM: provider is chosen by name from the provider registry. The default needs no secrets;
    # the recommended setup is `openai_compatible` (hosted open-weight models, see SPEC-platform).
    llm_provider: str = "ollama"
    llm_timeout_s: float = Field(default=120, gt=0)
    # Raise both for rate-limited free tiers: more attempts (each waits the Retry-After) and
    # fewer parallel batch calls (ingestion extraction).
    llm_max_attempts: int = Field(default=3, ge=1)
    llm_max_concurrency: int = Field(default=4, ge=1)

    # Hosted, OpenAI-compatible API (Groq by default)
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_api_key: SecretStr | None = None
    llm_model_smart: str = "qwen/qwen3.8-27b"
    llm_model_fast: str = "qwen/qwen3.8-27b"

    # Local Ollama (offline fallback)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model_smart: str = "qwen2.5:7b-instruct"
    ollama_model_fast: str = "llama3.2:3b"

    # Local models
    embedding_provider: str = "sentence-transformers"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = Field(default=384, gt=0)
    reranker_provider: str = "cross-encoder"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Observability
    langsmith_api_key: SecretStr | None = None
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    telemetry_store_prompts: bool = False


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings, loaded once from the environment and `.env`."""
    return Settings()
