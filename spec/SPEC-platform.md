# Spec: platform

Module id: `platform` · Package: `knowledge_assistant.platform` · Depends on: — · Status: **Approved** (2026-12-15)

## Objective

Provide the shared foundation every other module builds on: a reproducible local stack, typed configuration, database/graph connections, migrations, and the provider interfaces for the LLM and the embedder. Other modules never construct clients themselves; they receive them from `platform` factories.

## Scope

**In:** `docker-compose.yml`, `Dockerfile`, `.env.example`, settings, SQLAlchemy engine/session factory, Neo4j driver factory, Alembic setup, `LLMClient` + `Embedder` + `Reranker` protocols with real and fake implementations, health-check CLI, `pyproject.toml` (tooling config, import-linter contracts), pre-commit config.

**Out:** Any domain tables (each module owns its own migrations), telemetry recording (done by `telemetry`, which wraps the LLM client).

## Requirements

### Stack
- Services: `postgres` (`pgvector/pgvector:pg16`), `neo4j` (`neo4j:5-community`), `ollama` (`ollama/ollama`, port 11434, optional GPU via a compose profile `gpu`), `app` (built from `Dockerfile`, runs Streamlit on 8501).
- Named volumes for PG, Neo4j and Ollama models. Healthchecks on all three. `app` depends on healthy services.
- `python -m knowledge_assistant.platform pull-models` pulls the configured `OLLAMA_MODEL_SMART` / `OLLAMA_MODEL_FAST` through the Ollama HTTP API (`/api/pull`). It is idempotent and cross-platform (no bash needed on Windows).
- Alembic revision `0001_platform_baseline` creates the extensions `vector`, `pg_trgm` and `citext` and the schemas `identity, docs, telemetry, sessions, eval, agent` (`IF NOT EXISTS`). It is the single mechanism for local, test and CI databases. There is no init SQL, because CI service containers cannot mount init scripts.
- Postgres is published on host port **5433** (container 5432), because a native PostgreSQL may already use 5432 on dev machines.

### Settings (`pydantic-settings`, read from env / `.env`)
`DATABASE_URL` (default `postgresql+psycopg://ka:ka@localhost:5433/ka`), `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`, `LLM_PROVIDER` (default `ollama`, so the app runs with no secrets; recommended `openai_compatible`), `LLM_TIMEOUT_S` (default 120).
Hosted (`openai_compatible`): `LLM_BASE_URL` (default `https://api.groq.com/openai/v1`), `LLM_API_KEY` (`SecretStr`, required for this provider), `LLM_MODEL_SMART` and `LLM_MODEL_FAST` (both default `qwen/qwen3.8-27b`: ~0.1–0.25 s per reply on Groq and reliable under tight `max_tokens`; reasoning models such as `openai/gpt-oss-120b` spend hidden reasoning tokens from `max_tokens` and truncate JSON at small budgets, so they need extra headroom before being used as a tier).
Local (`ollama`): `OLLAMA_BASE_URL` (default `http://localhost:11434`), `OLLAMA_MODEL_SMART` (default `qwen2.5:7b-instruct`), `OLLAMA_MODEL_FAST` (default `llama3.2:3b`).
Other:  `EMBEDDING_MODEL` (default `BAAI/bge-small-en-v1.5`), `EMBEDDING_DIM` (384), `RERANKER_MODEL`, `LANGSMITH_API_KEY` (optional), `LOG_LEVEL`, `TELEMETRY_STORE_PROMPTS` (default `false`).
Secrets are typed as `SecretStr`. Settings load once through `get_settings()` (cached).

### Interfaces (public API)

```python
class LLMClient(Protocol):
    def complete(
        self, messages: Sequence[Message], *, tier: Literal["smart", "fast"],
        temperature: float, max_tokens: int, response_model: type[T] | None = None,
    ) -> LLMResult[T]: ...          # LLMResult: text | parsed, model, usage(in/out tokens), latency_ms
    def as_langchain(self, *, tier: ..., temperature: float) -> BaseChatModel: ...  # for LangGraph nodes

class Embedder(Protocol):
    dim: int
    def embed(self, texts: Sequence[str], *, kind: Literal["query", "passage"]) -> list[list[float]]: ...

class Reranker(Protocol):
    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...
```

- **Provider swap design:**
  - Implementations register in a provider registry (`llm/providers/__init__.py`: `{"openai_compatible": OpenAICompatibleLLMClient, "ollama": OllamaLLMClient, "fake": FakeLLM}`). `get_llm()` picks one by `LLM_PROVIDER`.
  - **Decision (Checkpoint P2, 2026-12-15):** local CPU inference measured 44–66 s per ~250-token structured reply (benchmark in `tasks/plan-platform.md`). The recommended configuration is therefore **hosted open-weight models** through `openai_compatible` (Groq by default; OpenRouter, Cerebras, Together or a self-hosted vLLM/TGI endpoint work by changing `LLM_BASE_URL` and the model names). **Ollama remains the offline fallback.** Hosted inference sends prompts (including document text) to the provider: acceptable for the synthetic corpus; real internal data needs a DPA or a self-hosted endpoint.
  - Adding a paid provider later means one new file (e.g. `providers/anthropic.py`) or just new `LLM_BASE_URL`/`LLM_API_KEY`/model values for any OpenAI-compatible service. No other module changes, enforced by the rule that nothing outside `platform` imports a provider SDK (an import-linter `forbidden` contract on `ollama`, `langchain_ollama`, `anthropic`, `openai`, `langchain_openai`).
  - Model *tiers* (`smart`/`fast`) are the only model vocabulary other modules use. They never name concrete models.
- `OpenAICompatibleLLMClient`: OpenAI chat-completions API via the `openai` SDK (SDK retries disabled; ours apply), `langchain-openai` `ChatOpenAI` for `as_langchain`. Structured output uses JSON mode (`response_format={"type": "json_object"}`) plus the schema in a system instruction, which works across services, then Pydantic validation and the repair retry. 429s carry `Retry-After`, which the retry policy honours.
- `OllamaLLMClient`: uses the Ollama HTTP API (`langchain-ollama` `ChatOllama` for `as_langchain`). Structured output uses Ollama's JSON-schema `format` parameter plus Pydantic validation, with one automatic repair retry on a validation failure.
- A provider **contract test suite** (`tests/unit/platform/test_llm_contract.py`, parametrized over providers; live providers marked `integration`) defines the behavior every provider must pass: text completion, structured output, usage reporting, timeout and the retry path. A future provider is accepted only when it passes this suite.
- Other implementations: `SentenceTransformerEmbedder` (applies the bge query instruction prefix for `kind="query"`, normalizes vectors), `CrossEncoderReranker`.
- Fakes (shipped in the package for tests): `FakeLLM` (scripted responses keyed by prompt substring, records calls), `FakeEmbedder` (deterministic hash → unit vector of `dim`), `FakeReranker`.
- Factories: `get_engine()`, `session_scope()`, `get_neo4j_driver()`, `get_llm()`, `get_embedder()`, `get_reranker()`. Models load lazily and once per process.
- Transient LLM errors (429/5xx/connection refused) are retried with exponential backoff (3 attempts, jitter), waiting at least the server's `Retry-After` when given. A hard timeout (`LLM_TIMEOUT_S`) applies to every call.

### Health check
`python -m knowledge_assistant.platform check` prints a table (Postgres reachable, `vector` extension present, schemas present, Neo4j reachable, embedder loads + dim matches, LLM ping on the `fast` tier unless `--no-llm`). It exits non-zero on any failure.

### Tooling
`pyproject.toml` configures ruff, mypy strict, pytest markers (`integration`, `eval`), coverage, and import-linter `layers`/`forbidden` contracts that mirror CAPABILITY-MAP.md. `.pre-commit-config.yaml` runs ruff, ruff-format, mypy, `detect-secrets`, end-of-file/trailing-whitespace, and a large-file check (> 2 MB).

### CI (GitHub Actions)
`.github/workflows/ci.yml` runs on PRs and pushes to `main`:
- **Job `quality`:** `uv sync`, then ruff, ruff format check, mypy, lint-imports, unit tests with coverage, and `sample_data validate`.
- **Job `integration`:** Postgres (pgvector) + Neo4j service containers, `alembic upgrade head`, `pytest -m integration` with the fake LLM. No Ollama in CI.
- The `eval` marker never runs in CI.

## Success Criteria

- [ ] On a clean clone, `docker compose up -d postgres neo4j` brings both services to healthy within 60 s.
- [ ] `uv run alembic upgrade head` succeeds on an empty DB and is idempotent.
- [ ] `platform check` passes with all green when the services are up and exits 1 with the failed component named when Neo4j is stopped.
- [ ] `FakeEmbedder` returns identical vectors for identical input across runs. `SentenceTransformerEmbedder` returns 384-dim unit vectors.
- [ ] `lint-imports` fails when a test file adds a forbidden import (e.g. `retrieval` importing `ui`). Verify once, then revert.
- [ ] Unit tests cover settings parsing, the retry policy (with fake transport) and the fakes.
- [ ] `OllamaLLMClient` passes the provider contract suite against the compose `ollama` service.
- [ ] `OpenAICompatibleLLMClient` passes the provider contract suite against the configured hosted service (Groq).
- [ ] **Swap drill:** switching `LLM_PROVIDER` to `fake` in `.env` runs the app and the integration suite with zero code changes outside `platform`.
- [ ] CI workflow is green on the first PR.

## Boundaries (module-specific)

- Ask first: adding a second real LLM provider implementation (paid subscription), changing `EMBEDDING_DIM`, changing default models.
- Never: put business logic here. Never read env vars outside `settings.py`. Never import a provider SDK outside `platform/llm/providers/`.
