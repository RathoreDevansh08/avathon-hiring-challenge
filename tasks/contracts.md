# Parallel build contract (modules 2–10)

Read this before touching code. It exists so nine agents can work at once without colliding.

## Interfaces are fixed

Each module's public API is defined in `src/knowledge_assistant/<package>/api.py` and re-exported from its `__init__.py`. Those signatures and models **are the contract**: implement them, don't change them. If the contract is genuinely wrong or missing something, implement the closest correct thing, keep the existing signatures working, and **report the deviation** in your final message. Never silently diverge.

You may add internal modules (`service.py`, `repository.py`, `nodes.py`, …) and private helpers freely. Additive public helpers are fine if you report them.

Shared vocabulary (sub types, roles, date kinds, link types, …) lives in `knowledge_assistant.sample_data.vocab` and is re-exported by `ingestion` and `retrieval`. Use the enums, never raw strings.

## Files you own (and only these)

| Module | Package | Also owns |
|---|---|---|
| telemetry | `telemetry/` | `migrations/versions/0003_telemetry.py` |
| sample-data | `sample_data/` (vocab + contracts are frozen) | `data/**`, `eval/golden_queries.yaml`, `eval/out_of_scope.yaml` |
| identity | `identity/` | `migrations/versions/0002_identity.py` |
| ingestion | `ingestion/` | `migrations/versions/0004_ingestion.py`, `tests/fixtures/corpus/` |
| retrieval | `retrieval/` | — |
| agent-workflow | `agent_workflow/` | (checkpoint tables via `PostgresSaver.setup()` in schema `agent`) |
| sessions | `sessions/` | `migrations/versions/0005_sessions.py` |
| evaluation | `evaluation/` | `migrations/versions/0006_evaluation.py`, `eval/judge/**` |
| ui | `ui/` | `docs/demo-script.md` |

Tests go in `tests/unit/<package>/` and `tests/integration/<package>/` (create both with an empty `__init__.py`-free layout like `tests/unit/platform/`).

**Never edit:** `platform/`, another module's package, `pyproject.toml`, `uv.lock`, `spec/**`, `tasks/**`, `CHANGELOG.md`, `README.md`, `.pre-commit-config.yaml`, `.secrets.baseline`. All dependencies you need are already installed: pydantic, sqlalchemy, psycopg, pgvector, alembic, neo4j, langchain-core, langgraph, langgraph-checkpoint-postgres, argon2-cffi, structlog, pypdf, python-docx, selectolax, reportlab, pyyaml, sentence-transformers, streamlit, httpx2. If something is missing, work around it and report it.

## Migration chain (fixed revision ids)

`0001` platform → `0002` identity → `0003` telemetry → `0004` ingestion → `0005` sessions → `0006` evaluation.
Write your file with exactly `revision = "<id>"` and `down_revision = "<previous id>"`, touching only your own schema. Hand-written `upgrade()` and `downgrade()` (see `migrations/README.md`).

## How to work

1. `export PATH="/c/Users/ratho/.local/bin:$PATH"` in every shell (git hooks need `uv`).
2. Create your branch from the current HEAD: `git switch -c feat/<module-id>/impl`.
3. Read: `AGENTS.md`, `spec/SPEC.md`, `spec/DATA-MODEL.md`, your `spec/SPEC-<module-id>.md`, your task list in `tasks/todo.md`, and the `api.py` of every module you depend on.
4. Implement **one task at a time**, then commit it:
   ```
   <type>(<module-id>): <summary>

   <why / what>

   Task: T<n>.<m>
   Spec: spec/SPEC-<module-id>.md#<section>
   Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
   ```
   The pre-commit hooks run ruff, ruff-format, mypy --strict and import-linter. Fix what they report; **no `# noqa`, `# type: ignore`, skips or weakened checks**.
5. Write unit tests (and integration tests where the spec calls for them) alongside each task, but **do not run pytest**: the user decided all tests run once at the end of the build. Lint and type checks via the hooks still apply.
6. Use dependency injection and the platform fakes (`FakeLLM`, `FakeEmbedder`, `FakeReranker`) so tests need no live LLM.
7. When done: `git push -u origin feat/<module-id>/impl`, then reply with: tasks completed (by id), files added, any contract deviations, any missing dependency, and anything left undone.

## Runtime facts

- Postgres `localhost:5433` (user/password/db `ka`), Neo4j `bolt://localhost:7687` (password in `.env`), both running.
- `.env` is git-ignored and therefore **not in your worktree**. If you need it (e.g. sample-data generation calls the LLM), copy it from `C:\Users\ratho\Documents\Personal\git\avathon-hiring-challenge\.env`. Never commit it or print the API key.
- LLM: `platform.get_llm()` with tiers `smart`/`fast` only. Default hosted model `qwen/qwen3.8-27b` on Groq (fast, free tier, rate-limited: be gentle, retries handle 429).
