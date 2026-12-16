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
- [x] Specs reflect the approved amendments. The commit follows the DEV-GUIDE format (`docs(spec): …`).
- [x] Credentials requested from the user before the push. Nothing credential-related is written to disk or git config.
- [x] PR merged into `main`.
**Verify:** `git log --oneline -1`, PR visible on GitHub.
**Depends on:** none · **Files:** `spec/SPEC-platform.md`, `spec/SPEC.md`, `tasks/*` · **Size:** XS

### T1.1: Project skeleton, typed settings, quality gate
**Description:** `uv` project on Python 3.12 with the `knowledge_assistant` package, the `platform` package with `settings.py` (`Settings`, cached `get_settings()`, `SecretStr` secrets), `.env.example`, `.gitignore`, and ruff/mypy/pytest/coverage config in `pyproject.toml` (markers `integration`, `eval`, `requires_ollama`).
**Acceptance:**
- [x] `uv sync` succeeds on a clean clone. `uv run python -c "from knowledge_assistant.platform import get_settings; get_settings()"` works with only `.env.example` copied.
- [x] Unit tests: defaults, env override, `SecretStr` not exposed in `repr`, invalid value (e.g. `EMBEDDING_DIM=abc`) raises.
- [x] The gate passes (minus lint-imports, which lands in T1.2).
**Verify:** gate · **Depends on:** T1.0
**Files:** `pyproject.toml`, `.gitignore`/`.env.example`, `src/knowledge_assistant/{__init__.py,platform/__init__.py,platform/api.py,platform/settings.py}`, `tests/unit/platform/test_settings.py` · **Size:** M

### T1.2: Pre-commit hooks and import-linter contracts
**Description:** `.pre-commit-config.yaml` (ruff, ruff-format, mypy, detect-secrets, eof/whitespace, large files > 2 MB) plus `.secrets.baseline`. Import-linter contracts in `pyproject.toml`: a layers contract mirroring CAPABILITY-MAP (missing modules marked optional), a "no streamlit outside ui" contract, and a "provider SDKs only in `platform.llm.providers`" contract (`include_external_packages = true`).
**Acceptance:**
- [x] `uv run pre-commit run --all-files` passes.
- [x] `uv run lint-imports` passes. A temporary forbidden import (e.g. `import ollama` in `platform/settings.py`) makes it fail. Verified, then reverted.
- [x] A dummy secret in a staged file is blocked by detect-secrets. Verified, then reverted.
**Verify:** gate + the two drills · **Depends on:** T1.1
**Files:** `.pre-commit-config.yaml`, `.secrets.baseline`, `pyproject.toml` · **Size:** S

### T1.3: Compose stack: Postgres (pgvector) and Neo4j
**Description:** `docker-compose.yml` with `postgres` (`pgvector/pgvector:pg16`, host port **5433**) and `neo4j` (`neo4j:5-community`, 7474/7687), named volumes, healthchecks, and credentials from `.env`.
**Acceptance:**
- [x] `docker compose up -d postgres neo4j` → both `healthy` within 60 s (`docker compose ps`).
- [x] No clash with the native PG on 5432.
- [x] `docker compose down` and then `up` keeps the data. `down -v` wipes it.
**Verify:** manual commands above (timed) · **Depends on:** T1.2
**Files:** `docker-compose.yml`, `.env.example` · **Size:** XS

### T1.4: DB engine factory and Alembic baseline
**Description:** `platform/db.py` (`get_engine()` with pool settings, `session_scope()` context manager), Alembic config, and revision `0001_platform_baseline` creating the extensions `vector`, `pg_trgm`, `citext` and the schemas `identity, docs, telemetry, sessions, eval, agent` with `IF NOT EXISTS`. Integration test conftest with a DB fixture.
**Acceptance:**
- [x] `uv run alembic upgrade head` succeeds on an empty DB. Running it twice is a no-op. `downgrade base` succeeds.
- [x] Integration test asserts the extensions and schemas exist and `session_scope` rolls back on exception.
- [x] Naming rule for future migrations documented in `migrations/README`.
**Verify:** gate + `uv run pytest -m integration tests/integration/platform`
**Depends on:** T1.3
**Files:** `alembic.ini`, `migrations/env.py`, `migrations/versions/0001_platform_baseline.py`, `src/knowledge_assistant/platform/db.py`, `tests/integration/{conftest.py,platform/test_db.py}` · **Size:** M

### T1.5: Health-check CLI (Postgres and Neo4j)
**Description:** `platform/graph.py` (`get_neo4j_driver()`), `platform/health.py` (a list of named checks, each returning ok/fail + detail), and `__main__.py` with `check [--no-llm]` printing a table. This task adds the PG, pgvector extension, schemas and Neo4j checks.
**Acceptance:**
- [x] With services up: exit 0, all rows green.
- [x] With `docker compose stop neo4j`: exit 1 and the Neo4j row shows the error. The other rows still run.
- [x] Unit tests for check aggregation/exit code with stub checks.
**Verify:** gate + manual up/stop drill · **Depends on:** T1.4
**Files:** `platform/{graph.py,health.py,__main__.py,api.py}`, `tests/unit/platform/test_health.py` · **Size:** M

### ✅ Checkpoint P1: Foundation
- [x] Gate + integration tests green
- [x] `platform check` green on a fresh `docker compose down -v && up`
- [x] PR for `chore/platform/tooling` and `feat/platform/infra-db` merged
- [x] Human review before the LLM work

### T1.6: LLMClient interface, FakeLLM, provider registry, contract suite
**Description:** `llm/base.py` (`LLMClient` protocol, `Message`, `LLMResult[T]`, `Usage`, `Tier`, `LLMError`/`LLMTimeout`/`LLMOutputInvalid`), `llm/fake.py` (`FakeLLM`: scripted responses by prompt substring, records calls, supports `response_model`; `as_langchain` via langchain-core's fake chat model), and the `llm/providers` registry plus `get_llm()`. Contract suite `tests/unit/platform/test_llm_contract.py` parametrized over providers (only `fake` for now).
**Acceptance:**
- [x] `LLM_PROVIDER=fake` → `get_llm()` returns a `FakeLLM`. An unknown provider raises a clear error listing the valid ones.
- [x] The contract suite passes for `fake`: text completion, structured output into a Pydantic model, usage populated, `as_langchain` invocable.
- [x] mypy strict passes on the generic `LLMResult[T]`.
**Verify:** gate · **Depends on:** T1.5
**Files:** `platform/llm/{base.py,fake.py,providers/__init__.py}`, `platform/api.py`, `tests/unit/platform/test_llm_contract.py` · **Size:** M

### T1.7: Retry and timeout policy
**Description:** `llm/retry.py`: exponential backoff with jitter (3 attempts) on retryable errors (429, 5xx, connection refused) and a hard timeout from `LLM_TIMEOUT_S`. No retry on 4xx validation errors. Implemented as a wrapper that every provider gets through the registry.
**Acceptance:**
- [x] Unit tests with a fake transport: success after 2 failures, giving up after 3, no retry on a non-retryable error, timeout raises `LLMTimeout`. Sleep and clock are injected (no real waiting).
- [x] Contract suite gains a "retry path" case that passes for `fake`.
**Verify:** gate · **Depends on:** T1.6
**Files:** `platform/llm/retry.py`, `platform/llm/providers/__init__.py`, `tests/unit/platform/{test_retry.py,test_llm_contract.py}` · **Size:** S

### T1.8: Ollama provider (compose service, pull-models, health check)
**Description:** Add the `ollama` service to compose (volume, healthcheck, `gpu` profile). `providers/ollama.py` (`OllamaLLMClient`: HTTP chat API, JSON-schema `format` + Pydantic validation + one repair retry, usage from `prompt_eval_count`/`eval_count`, `as_langchain` via `ChatOllama`). A `pull-models` CLI subcommand, and an LLM ping row in `check`.
**Acceptance:**
- [x] `docker compose up -d ollama && uv run python -m knowledge_assistant.platform pull-models` pulls both tier models. A re-run is a no-op.
- [x] Contract suite passes for `ollama` (`pytest -m "integration and requires_ollama"`). Structured output is valid in ≥ 9/10 repeated runs.
- [x] `platform check` shows LLM ping with model + latency. `--no-llm` skips it.
- [x] **Benchmark recorded** in this file's notes: p50 latency for a ~300-token structured response, both tiers. If > 30 s, raise the model-default question at the checkpoint.
**Verify:** gate + the commands above · **Depends on:** T1.7
**Files:** `docker-compose.yml`, `platform/llm/providers/{__init__.py,ollama.py}`, `platform/{__main__.py,health.py}`, `tests/integration/platform/test_ollama_contract.py` · **Size:** M

### T1.8b: Hosted open-model provider (OpenAI-compatible, Groq default)
**Description:** Checkpoint P2 decision (2026-12-15): local CPU inference is 44–66 s per reply, so hosted open-weight models become the recommended configuration and Ollama the offline fallback. Add an `openai_compatible` provider (Groq, OpenRouter, Cerebras, Together, self-hosted vLLM/TGI…) using `LLM_BASE_URL` + `LLM_API_KEY` + `LLM_MODEL_*`; Ollama moves to its own `OLLAMA_MODEL_*` settings. Retries honour `Retry-After` on 429.
**Acceptance:**
- [x] Unit tests (mock HTTP transport): text + usage, JSON mode with schema instruction, 429 + `Retry-After` → transient with delay, 5xx/connection → transient, timeout → `LLMTimeout`, 401/403 → configuration error, missing key → clear error.
- [x] `call_with_retry` waits at least `Retry-After`, and raises `LLMTimeout` if that would pass the deadline.
- [x] Contract suite parametrized with `openai_compatible` (`integration` + `requires_llm_api`); passes against Groq once the user adds a key.
- [x] `.env` prepared with the hosted block; only `LLM_API_KEY` left for the user. Ollama contract + `pull-models` still work via `OLLAMA_MODEL_*`.
**Verify:** gate; `pytest -m requires_llm_api` after the key is added · **Depends on:** T1.8
**Files:** `platform/settings.py`, `platform/llm/{errors.py,retry.py,providers/__init__.py,providers/openai_compatible.py,providers/ollama.py}`, tests, `spec/SPEC-platform.md`, `.env.example` · **Size:** M

### ✅ Checkpoint P2: LLM layer
- [ ] Gate + integration (incl. `requires_ollama`) green
- [ ] Benchmark reviewed. Model defaults confirmed or changed (ask first)
- [ ] PR `feat/platform/llm` merged

### T1.9: Embedder (fake and sentence-transformers)
**Description:** `models/embedder.py`: `Embedder` protocol, `FakeEmbedder` (sha256 → seeded unit vector of `dim`), `SentenceTransformerEmbedder` (bge query instruction prefix for `kind="query"`, normalized, batched, lazy load once per process). `get_embedder()` selects fake/real via settings (`EMBEDDING_PROVIDER`, default `sentence-transformers`). CPU torch index in `pyproject.toml`. Add an embedder row to `check`.
**Acceptance:**
- [x] Unit: `FakeEmbedder` is deterministic across processes, has the right dim and unit norm.
- [x] Integration: the real model returns 384-dim unit vectors. Query vs passage of a paraphrase scores a higher cosine than of an unrelated sentence.
- [x] `check` shows the embedder model + dim and fails if the dim ≠ `EMBEDDING_DIM`.
**Verify:** gate + `pytest -m integration tests/integration/platform/test_embedder.py` · **Depends on:** T1.5
**Files:** `pyproject.toml`, `platform/models/embedder.py`, `platform/{api.py,health.py}`, `tests/{unit,integration}/platform/test_embedder.py` · **Size:** M

### T1.10: Reranker (fake and cross-encoder)
**Description:** `models/reranker.py`: `Reranker` protocol, `FakeReranker` (token-overlap score), `CrossEncoderReranker` (`RERANKER_MODEL`, lazy load). `get_reranker()`.
**Acceptance:**
- [ ] Unit: `FakeReranker` ranks an overlapping passage above a disjoint one, deterministically.
- [ ] Integration: the real cross-encoder ranks the relevant passage first for 3 hand-written query/passage sets.
**Status:** implemented 2026-12-15; tests written, run deferred to the end-of-build test pass (user decision).
**Verify:** gate + integration test · **Depends on:** T1.9
**Files:** `platform/models/reranker.py`, `platform/api.py`, `tests/{unit,integration}/platform/test_reranker.py` · **Size:** S

### T1.11: Dockerfile and app service
**Description:** Multi-stage `Dockerfile` (uv, Python 3.12-slim, CPU torch, non-root user, HF cache volume) and an `app` service in compose depending on healthy services, running `alembic upgrade head`, then Streamlit. A placeholder `ui/app.py` renders the `platform check` results. This is a scaffold that the `ui` module replaces later, and the only allowed exception to "edit only your module" in this plan.
**Acceptance:**
- [ ] `docker compose up --build` → `http://localhost:8501` shows the health table, all green (`--no-llm` behavior if Ollama is absent).
- [ ] The image runs as non-root. The image size is reported in the PR.
**Status:** implemented 2026-12-15; image build + `compose up` verification deferred to the end-of-build test pass (user decision).
**Verify:** manual + `docker compose ps` · **Depends on:** T1.8, T1.10
**Files:** `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `src/knowledge_assistant/ui/{__init__.py,app.py}` · **Size:** M

### T1.12: CI workflow and swap drill
**Description:** `.github/workflows/ci.yml`. Job `quality`: uv cache, gate. Job `integration`: pgvector + Neo4j service containers, `alembic upgrade head`, `pytest -m "integration and not requires_ollama"` with `LLM_PROVIDER=fake`, HF cache. The `sample_data validate` step is added later, when that module exists (noted in the workflow).
**Acceptance:**
- [ ] Both jobs green on the PR.
- [ ] Swap drill: the integration job runs on `LLM_PROVIDER=fake` with no code differences. Locally, setting `.env` to `fake` serves the app page.
- [ ] All SPEC-platform success criteria checked off (or deferred with a reason).
**Status:** implemented 2026-12-15; CI run and swap drill verified on the PR / end-of-build pass (user decision).
**Verify:** GitHub Actions run link · **Depends on:** T1.11
**Files:** `.github/workflows/ci.yml`, `spec/SPEC-platform.md` (tick criteria), `CHANGELOG.md` · **Size:** S

### ✅ Checkpoint P3: Platform complete
- [ ] Every SPEC-platform success criterion met
- [ ] CI green on `main`
- [ ] Human review → then write `tasks/plan-telemetry.md` (and optionally plan sample-data/identity in parallel)

---

# Parallel build: modules 2–10 (contract-first, started 2026-12-15)

User decisions: contract-first with one agent per module in its own worktree; tests are written per task but **run once at the end** (end-of-build test pass); lighter evaluation. Interfaces are fixed in `src/knowledge_assistant/<module>/api.py` (see [contracts.md](contracts.md)). Each agent commits one task at a time with a `Task: Tn.m` trailer; the orchestrator ticks this list from those commits. Legend: `[ ]` pending · `[~]` in progress · `[x]` committed by the agent (tests not yet run).

## Module 2: telemetry — branch `feat/telemetry/impl`
- [x] T2.1 Migration `0003_telemetry`: traces, llm_calls, retrieval_events, agent_steps, feedback + analytics views
- [x] T2.2 Tracing: `trace`/`traced`/`current_trace_id` (contextvars, nested spans) + structlog `configure_logging`
- [x] T2.3 Buffered sink: batch flush (2 s / 100 events), bounded 10k drop-oldest, never raises; `record_*`, `flush`
- [x] T2.4 `instrument()` LLM wrapper: one `llm_calls` row per model call; prompt hash vs `TELEMETRY_STORE_PROMPTS`; LangSmith toggle
- [x] T2.5 Unit + integration tests (written, run at the end)

## Module 3: sample-data — branch `feat/sample-data/impl`
- [x] T3.1 Loaders: `iter_corpus`, `load_seed`, `load_planted_facts/links`, `load_extraction_truth`
- [x] T3.2 `scenario.yaml` + seed registries: 4 teams, ~12 users with aliases, external contacts, entities with aliases, access items, user_access (≥1 restricted user)
- [x] T3.3 Generator: LLM prose from the scenario with facts/links/extraction truth planted by template; renders md/json/html/pdf/docx
- [x] T3.4 Committed corpus (~200 docs, all 12 sub_types, ≥5 formats) + `planted_facts.yaml` (≥40) + `planted_links.yaml` (≥60) + `data/ground_truth/extractions.yaml`
- [x] T3.5 `validate` + CLI (`python -m knowledge_assistant.sample_data validate|generate`)
- [x] T3.6 Golden-set draft for evaluation: `eval/golden_queries.yaml` (≥20 in-scope incl. ≥8 relational), `eval/out_of_scope.yaml` (≥10), ≥3 ACL probes
- [x] T3.7 Unit tests (written, run at the end)

## Module 4: identity — branch `feat/identity/impl`
- [x] T4.1 Migration `0002_identity`: teams, users (aliases), access_items, user_access_items, auth_sessions, login_events
- [x] T4.2 argon2id hashing, `authenticate` with timing equalization, 5-failure / 15-min lockout
- [x] T4.3 Session tokens (SHA-256 stored, 8 h sliding TTL), `resolve_session`, `logout`, `get_access_context`
- [x] T4.4 `seed` from data/seed + CLI, `list_users`, `PasswordAuthProvider`
- [x] T4.5 Unit + integration tests (written, run at the end)

## Module 5: ingestion — branch `feat/ingestion/impl`
- [x] T5.1 Migration `0004_ingestion`: `docs` schema tables + all indexes (DATA-MODEL §6)
- [x] T5.2 Parsers (md/txt/json/html/pdf/docx) + structure/message-aware chunker (speakers, event_at)
- [x] T5.3 Embedding + per-document replace into Postgres (documents, chunks, people, dates, attributes, denormalized arrays)
- [x] T5.4 LLM extraction per sub_type with evidence-span check, cached by content_hash
- [x] T5.5 Resolution of people/entities/topics to canonical ids (registries → full-text → embedding → provisional)
- [x] T5.6 Linking: system links, type-pair rules for mentions, thread/series, SIMILAR_TO, derived WORKS_ON
- [x] T5.7 Neo4j projection (constraints, indexes, UNWIND batches) + `graph_sync --verify`
- [x] T5.8 `run_ingestion` orchestration, report, CLI, prune; `ingest_upload`; registry lookups
- [x] T5.9 Unit + integration tests (written, run at the end)

## Module 6: retrieval — branch `feat/retrieval/impl`
- [x] T6.1 Filter compiler → one SQL statement, ACL first (arrays, EXISTS on doc_people/doc_dates, jsonb, speakers)
- [x] T6.2 FTS, semantic (HNSW iterative scan), RRF hybrid; chunk→doc aggregation, snippets
- [x] T6.3 `resolve_mentions` + graph-anchored third ranking signal
- [x] T6.4 The 9 graph templates with ACL-on-every-node, supernode guard, IDF topic weight, 2 s timeout
- [x] T6.5 Graph expansion, cross-encoder rerank, supersede demotion
- [x] T6.6 `list_filter_options`, `list_action_items`, `list_decisions`; telemetry events
- [x] T6.7 Unit + integration tests (written, run at the end)

## Module 7: agent-workflow — branch `feat/agent-workflow/impl`
- [x] T7.1 State model, LangGraph skeleton, PostgresSaver in schema `agent`
- [x] T7.2 Guardrail (rule pre-filter + LLM) and refuse path
- [x] T7.3 `understand_query`: NL → `SearchFilters` (roles, date kinds, entities…), question shape, categories
- [x] T7.4 `select_configs` with hard per-category bounds and clamping
- [x] T7.5 Category agents (parallel `Send`): retrieval + allow-listed graph tools → findings
- [x] T7.6 `merge_rerank`, cited `synthesize`, `verify` with ≤1 revision
- [x] T7.7 HITL interrupts (plan/sources/answer), auto mode, `start_run`/`resume`/`get_run`/`list_steps`, ownership checks
- [x] T7.8 `rewind` (stretch)
- [x] T7.9 Unit + integration tests with FakeLLM (written, run at the end)

## Module 8: sessions — branch `feat/sessions/impl`
- [x] T8.1 Migration `0005_sessions`: search_sessions, session_queries, session_files, `mv_popular_searches`
- [x] T8.2 create / rename / visibility / archive; `record_search`, `record_answer`
- [x] T8.3 Keyset-paginated history + public feed; `get_session` with the public-session ACL leak rule
- [x] T8.4 `popular_searches`; `add_session_file` (stretch, via `ingestion.ingest_upload`)
- [x] T8.5 Unit + integration tests incl. the leak test (written, run at the end)

## Module 9: evaluation (lighter scope) — branch `feat/evaluation/impl`
- [x] T9.1 Migration `0006_evaluation`: eval.runs, eval.query_results, eval.metric_summary
- [x] T9.2 Metric functions: P@k, R@k, MRR, nDCG@10, citation precision, key-fact recall, refusal accuracy, ACL violations, filter-extraction F1
- [x] T9.3 LLM judge (faithfulness, answer relevance) with versioned prompts in `eval/judge/`
- [x] T9.4 Runner over `hybrid` vs `hybrid+graph` + CLI
- [x] T9.5 Report writer (Markdown + CSV, deltas, targets) + `tests/eval/test_thresholds.py`
- [x] T9.6 Unit tests for metrics (written, run at the end)

## Module 10: ui — branch `feat/ui/impl`
- [x] T10.1 App shell, login page and session gate
- [x] T10.2 Sidebar: new session, history, public sessions, popular searches
- [x] T10.3 Filter bar + "More filters" + Public/Private and Semantic/FTS toggles + results with Related expander
- [x] T10.4 Agent panel: step timeline, HITL approve/edit/regenerate, auto-approve, jump-to-step, citations, feedback
- [x] T10.5 File upload (stretch) + user-safe errors with trace ids
- [x] T10.6 AppTest smoke tests + `docs/demo-script.md`

## End-of-build checkpoint
- [x] All module branches merged into the integration branch; migrations chain 0001→0006 applies cleanly
- [x] Full test pass (unit + integration: 854 passed, 88.8% combined coverage) and fixes
- [~] Corpus ingested (203 docs, 317 chunks, 368 links; graph-sync drift = none). Extraction was seeded from `data/ground_truth/extractions.yaml` because of Groq free-tier limits (100 requests/day). The full evaluation run and report are still pending; a retrieval-only check over the golden set gives recall@5 = 82% with 0 ACL leaks
- [ ] `docker compose up --build` serves the full app; CI green (not verified yet)

## Integration (branch `chore/integration`)
- [x] I.1 agent-workflow: steps read from the pre-start checkpoint without a full state
- [x] I.2 retrieval: `related` filter resolved through the graph; role EXISTS aliased; spans as `int4range`; RRF rank fix
- [x] I.3 sample-data: empty banned-name list no longer drops every prose sentence
- [x] I.4 ui: whole-corpus toggle no longer sticks; source review reads the agent's `candidates`
- [x] I.5 platform: `LLM_MAX_ATTEMPTS` / `LLM_MAX_CONCURRENCY` for rate-limited tiers
- [x] I.6 ingestion: topic vocabulary covers every scenario topic; uploads keep the sessions doc id
- [x] I.7 agent-workflow: guessed filters that match no accessible chunk are dropped (fixes summaries always saying "Not found")
- [x] I.8 End-to-end run of the Streamlit app on the sample data
- [x] I.9 Technical write-up ([WRITEUP.md](../WRITEUP.md))
- [ ] I.10 Fix the truncated query text of `GQ-REL-04` in `eval/golden_queries.yaml`
- [ ] I.11 Re-run ingestion with real LLM extraction, then run the evaluation and publish the report
