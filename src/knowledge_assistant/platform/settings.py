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

    # LLM: provider is chosen by name from the provider registry
    llm_provider: str = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    llm_model_smart: str = "qwen2.5:7b-instruct"
    llm_model_fast: str = "llama3.2:3b"
    llm_timeout_s: float = Field(default=120, gt=0)
    llm_api_key: SecretStr | None = None

    # Local models
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = Field(default=384, gt=0)
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Observability
    langsmith_api_key: SecretStr | None = None
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    telemetry_store_prompts: bool = False


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings, loaded once from the environment and `.env`."""
    return Settings()
