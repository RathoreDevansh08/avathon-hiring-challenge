# Changelog

All notable changes are recorded here, following [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [SemVer](https://semver.org/) (`0.x` until the demo).

## [Unreleased]

### Added — platform module
- Project skeleton (`uv`, Python 3.12), typed settings, quality gate: ruff, mypy strict, import-linter contracts mirroring the capability map, pre-commit with detect-secrets.
- Docker Compose stack: Postgres 16 + pgvector 0.8 (host port 5433), Neo4j 5.26, optional Ollama, and the `app` service (non-root image, Streamlit on 8501).
- DB engine factory and `session_scope`; Alembic baseline creating extensions and the six module schemas.
- Neo4j driver factory; `python -m knowledge_assistant.platform check [--no-llm]` and `pull-models`.
- Provider-neutral LLM client: structured output with one repair retry, retries with backoff/jitter that honour `Retry-After`, overall deadline (`LLM_TIMEOUT_S`). Providers: `openai_compatible` (hosted open-weight models, Groq default), `ollama` (offline fallback), `fake`. Shared provider contract test suite.
- Embedder (`bge-small-en-v1.5`, CPU) and reranker (`ms-marco-MiniLM-L-6-v2` cross-encoder), each with a deterministic fake.
- GitHub Actions CI: quality job and an integration job against Postgres/Neo4j service containers with the fake LLM.

### Decided
- Checkpoint P2: hosted open-weight models (`qwen/qwen3.8-27b` on Groq) are the recommended LLM configuration; local CPU inference measured 44–66 s per structured reply.
