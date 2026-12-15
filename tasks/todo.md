# Task List

Active module: **platform** ([plan](plan-platform.md), [spec](../spec/SPEC-platform.md))

Common verification (the "gate") referenced below:
```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run lint-imports
uv run pytest -m "not integration and not eval" --cov=knowledge_assistant
```

---

## Module 1: platform

### T1.0: Commit approved specs and guides; first push
**Description:** The specs, CAPABILITY-MAP, DEV-GUIDE, AGENTS.md, CLAUDE.md and `tasks/` are committed and pushed on branch `docs/spec/initial-specs` before the build step starts (user request, 2026-12-15). This task applies the three spec amendments from plan-platform.md on the same branch, pushes, and opens the PR to `main`.
**Acceptance:**
- [ ] Specs reflect the approved amendments. The commit follows the DEV-GUIDE format (`docs(spec): …`).
- [ ] Credentials requested from the user before the push. Nothing credential-related is written to disk or git config.
- [ ] PR merged into `main`.
**Verify:** `git log --oneline -1`, PR visible on GitHub.
**Depends on:** none · **Files:** `spec/SPEC-platform.md`, `spec/SPEC.md`, `tasks/*` · **Size:** XS

### T1.1: Project skeleton, typed settings, quality gate
**Description:** `uv` project on Python 3.12 with the `knowledge_assistant` package, the `platform` package with `settings.py` (`Settings`, cached `get_settings()`, `SecretStr` secrets), `.env.example`, `.gitignore`, `.gitattributes`, and ruff/mypy/pytest/coverage config in `pyproject.toml` (markers `integration`, `eval`, `requires_ollama`).
**Acceptance:**
- [ ] `uv sync` succeeds on a clean clone. `uv run python -c "from knowledge_assistant.platform import get_settings; get_settings()"` works with only `.env.example` copied.
- [ ] Unit tests: defaults, env override, `SecretStr` not exposed in `repr`, invalid value (e.g. `EMBEDDING_DIM=abc`) raises.
- [ ] The gate passes (minus lint-imports, which lands in T1.2).
**Verify:** gate · **Depends on:** T1.0
**Files:** `pyproject.toml`, `.gitignore`/`.gitattributes`/`.env.example`, `src/knowledge_assistant/{__init__.py,platform/__init__.py,platform/api.py,platform/settings.py}`, `tests/unit/platform/test_settings.py` · **Size:** M

### T1.2: Pre-commit hooks and import-linter contracts
**Description:** `.pre-commit-config.yaml` (ruff, ruff-format, mypy, detect-secrets, eof/whitespace, large files > 2 MB) plus `.secrets.baseline`. Import-linter contracts in `pyproject.toml`: a layers contract mirroring CAPABILITY-MAP (missing modules marked optional), a "no streamlit outside ui" contract, and a "provider SDKs only in `platform.llm.providers`" contract (`include_external_packages = true`).
**Acceptance:**
- [ ] `uv run pre-commit run --all-files` passes.
- [ ] `uv run lint-imports` passes. A temporary forbidden import (e.g. `import ollama` in `platform/settings.py`) makes it fail. Verified, then reverted.
- [ ] A dummy secret in a staged file is blocked by detect-secrets. Verified, then reverted.
**Verify:** gate + the two drills · **Depends on:** T1.1
**Files:** `.pre-commit-config.yaml`, `.secrets.baseline`, `pyproject.toml` · **Size:** S

### T1.3: Compose stack: Postgres (pgvector) and Neo4j
**Description:** `docker-compose.yml` with `postgres` (`pgvector/pgvector:pg16`, host port **5433**) and `neo4j` (`neo4j:5-community`, 7474/7687), named volumes, healthchecks, and credentials from `.env`.
**Acceptance:**
- [ ] `docker compose up -d postgres neo4j` → both `healthy` within 60 s (`docker compose ps`).
- [ ] No clash with the native PG on 5432.
- [ ] `docker compose down` and then `up` keeps the data. `down -v` wipes it.
**Verify:** manual commands above (timed) · **Depends on:** T1.2
**Files:** `docker-compose.yml`, `.env.example` · **Size:** XS

### T1.4: DB engine factory and Alembic baseline
**Description:** `platform/db.py` (`get_engine()` with pool settings, `session_scope()` context manager), Alembic config, and revision `0001_platform_baseline` creating the extensions `vector`, `pg_trgm`, `citext` and the schemas `identity, docs, telemetry, sessions, eval, agent` with `IF NOT EXISTS`. Integration test conftest with a DB fixture.
**Acceptance:**
- [ ] `uv run alembic upgrade head` succeeds on an empty DB. Running it twice is a no-op. `downgrade base` succeeds.
- [ ] Integration test asserts the extensions and schemas exist and `session_scope` rolls back on exception.
- [ ] Naming rule for future migrations documented in `migrations/README`.
**Verify:** gate + `uv run pytest -m integration tests/integration/platform`
**Depends on:** T1.3
**Files:** `alembic.ini`, `migrations/env.py`, `migrations/versions/0001_platform_baseline.py`, `src/knowledge_assistant/platform/db.py`, `tests/integration/{conftest.py,platform/test_db.py}` · **Size:** M

### T1.5: Health-check CLI (Postgres and Neo4j)
**Description:** `platform/graph.py` (`get_neo4j_driver()`), `platform/health.py` (a list of named checks, each returning ok/fail + detail), and `__main__.py` with `check [--no-llm]` printing a table. This task adds the PG, pgvector extension, schemas and Neo4j checks.
**Acceptance:**
- [ ] With services up: exit 0, all rows green.
- [ ] With `docker compose stop neo4j`: exit 1 and the Neo4j row shows the error. The other rows still run.
- [ ] Unit tests for check aggregation/exit code with stub checks.
**Verify:** gate + manual up/stop drill · **Depends on:** T1.4
**Files:** `platform/{graph.py,health.py,__main__.py,api.py}`, `tests/unit/platform/test_health.py` · **Size:** M

### ✅ Checkpoint P1: Foundation
- [ ] Gate + integration tests green
- [ ] `platform check` green on a fresh `docker compose down -v && up`
- [ ] PR for `chore/platform/tooling` and `feat/platform/infra-db` merged
- [ ] Human review before the LLM work

### T1.6: LLMClient interface, FakeLLM, provider registry, contract suite
**Description:** `llm/base.py` (`LLMClient` protocol, `Message`, `LLMResult[T]`, `Usage`, `Tier`, `LLMError`/`LLMTimeout`/`LLMOutputInvalid`), `llm/fake.py` (`FakeLLM`: scripted responses by prompt substring, records calls, supports `response_model`; `as_langchain` via langchain-core's fake chat model), and the `llm/providers` registry plus `get_llm()`. Contract suite `tests/unit/platform/test_llm_contract.py` parametrized over providers (only `fake` for now).
**Acceptance:**
- [ ] `LLM_PROVIDER=fake` → `get_llm()` returns a `FakeLLM`. An unknown provider raises a clear error listing the valid ones.
- [ ] The contract suite passes for `fake`: text completion, structured output into a Pydantic model, usage populated, `as_langchain` invocable.
- [ ] mypy strict passes on the generic `LLMResult[T]`.
**Verify:** gate · **Depends on:** T1.5
**Files:** `platform/llm/{base.py,fake.py,providers/__init__.py}`, `platform/api.py`, `tests/unit/platform/test_llm_contract.py` · **Size:** M

### T1.7: Retry and timeout policy
**Description:** `llm/retry.py`: exponential backoff with jitter (3 attempts) on retryable errors (429, 5xx, connection refused) and a hard timeout from `LLM_TIMEOUT_S`. No retry on 4xx validation errors. Implemented as a wrapper that every provider gets through the registry.
**Acceptance:**
- [ ] Unit tests with a fake transport: success after 2 failures, giving up after 3, no retry on a non-retryable error, timeout raises `LLMTimeout`. Sleep and clock are injected (no real waiting).
- [ ] Contract suite gains a "retry path" case that passes for `fake`.
**Verify:** gate · **Depends on:** T1.6
**Files:** `platform/llm/retry.py`, `platform/llm/providers/__init__.py`, `tests/unit/platform/{test_retry.py,test_llm_contract.py}` · **Size:** S

### T1.8: Ollama provider (compose service, pull-models, health check)
**Description:** Add the `ollama` service to compose (volume, healthcheck, `gpu` profile). `providers/ollama.py` (`OllamaLLMClient`: HTTP chat API, JSON-schema `format` + Pydantic validation + one repair retry, usage from `prompt_eval_count`/`eval_count`, `as_langchain` via `ChatOllama`). A `pull-models` CLI subcommand, and an LLM ping row in `check`.
**Acceptance:**
- [ ] `docker compose up -d ollama && uv run python -m knowledge_assistant.platform pull-models` pulls both tier models. A re-run is a no-op.
- [ ] Contract suite passes for `ollama` (`pytest -m "integration and requires_ollama"`). Structured output is valid in ≥ 9/10 repeated runs.
- [ ] `platform check` shows LLM ping with model + latency. `--no-llm` skips it.
- [ ] **Benchmark recorded** in this file's notes: p50 latency for a ~300-token structured response, both tiers. If > 30 s, raise the model-default question at the checkpoint.
**Verify:** gate + the commands above · **Depends on:** T1.7
**Files:** `docker-compose.yml`, `platform/llm/providers/{__init__.py,ollama.py}`, `platform/{__main__.py,health.py}`, `tests/integration/platform/test_ollama_contract.py` · **Size:** M

### ✅ Checkpoint P2: LLM layer
- [ ] Gate + integration (incl. `requires_ollama`) green
- [ ] Benchmark reviewed. Model defaults confirmed or changed (ask first)
- [ ] PR `feat/platform/llm` merged

### T1.9: Embedder (fake and sentence-transformers)
**Description:** `models/embedder.py`: `Embedder` protocol, `FakeEmbedder` (sha256 → seeded unit vector of `dim`), `SentenceTransformerEmbedder` (bge query instruction prefix for `kind="query"`, normalized, batched, lazy load once per process). `get_embedder()` selects fake/real via settings (`EMBEDDING_PROVIDER`, default `sentence-transformers`). CPU torch index in `pyproject.toml`. Add an embedder row to `check`.
**Acceptance:**
- [ ] Unit: `FakeEmbedder` is deterministic across processes, has the right dim and unit norm.
- [ ] Integration: the real model returns 384-dim unit vectors. Query vs passage of a paraphrase scores a higher cosine than of an unrelated sentence.
- [ ] `check` shows the embedder model + dim and fails if the dim ≠ `EMBEDDING_DIM`.
**Verify:** gate + `pytest -m integration tests/integration/platform/test_embedder.py` · **Depends on:** T1.5
**Files:** `pyproject.toml`, `platform/models/embedder.py`, `platform/{api.py,health.py}`, `tests/{unit,integration}/platform/test_embedder.py` · **Size:** M

### T1.10: Reranker (fake and cross-encoder)
**Description:** `models/reranker.py`: `Reranker` protocol, `FakeReranker` (token-overlap score), `CrossEncoderReranker` (`RERANKER_MODEL`, lazy load). `get_reranker()`.
**Acceptance:**
- [ ] Unit: `FakeReranker` ranks an overlapping passage above a disjoint one, deterministically.
- [ ] Integration: the real cross-encoder ranks the relevant passage first for 3 hand-written query/passage sets.
**Verify:** gate + integration test · **Depends on:** T1.9
**Files:** `platform/models/reranker.py`, `platform/api.py`, `tests/{unit,integration}/platform/test_reranker.py` · **Size:** S

### T1.11: Dockerfile and app service
**Description:** Multi-stage `Dockerfile` (uv, Python 3.12-slim, CPU torch, non-root user, HF cache volume) and an `app` service in compose depending on healthy services, running `alembic upgrade head`, then Streamlit. A placeholder `ui/app.py` renders the `platform check` results. This is a scaffold that the `ui` module replaces later, and the only allowed exception to "edit only your module" in this plan.
**Acceptance:**
- [ ] `docker compose up --build` → `http://localhost:8501` shows the health table, all green (`--no-llm` behavior if Ollama is absent).
- [ ] The image runs as non-root. The image size is reported in the PR.
**Verify:** manual + `docker compose ps` · **Depends on:** T1.8, T1.10
**Files:** `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `src/knowledge_assistant/ui/{__init__.py,app.py}` · **Size:** M

### T1.12: CI workflow and swap drill
**Description:** `.github/workflows/ci.yml`. Job `quality`: uv cache, gate. Job `integration`: pgvector + Neo4j service containers, `alembic upgrade head`, `pytest -m "integration and not requires_ollama"` with `LLM_PROVIDER=fake`, HF cache. The `sample_data validate` step is added later, when that module exists (noted in the workflow).
**Acceptance:**
- [ ] Both jobs green on the PR.
- [ ] Swap drill: the integration job runs on `LLM_PROVIDER=fake` with no code differences. Locally, setting `.env` to `fake` serves the app page.
- [ ] All SPEC-platform success criteria checked off (or deferred with a reason).
**Verify:** GitHub Actions run link · **Depends on:** T1.11
**Files:** `.github/workflows/ci.yml`, `spec/SPEC-platform.md` (tick criteria), `CHANGELOG.md` · **Size:** S

### ✅ Checkpoint P3: Platform complete
- [ ] Every SPEC-platform success criterion met
- [ ] CI green on `main`
- [ ] Human review → then write `tasks/plan-telemetry.md` (and optionally plan sample-data/identity in parallel)
