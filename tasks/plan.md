# Implementation Plan: Enterprise Knowledge Assistant (roadmap)

Status: **Approved** (2026-12-15) · Created 2026-12-15

## Overview

We build the modules in CAPABILITY-MAP.md in build order. Each module gets its own detailed plan (`tasks/plan-<module-id>.md`), written **just in time** when the previous module's checkpoint passes. Later plans then build on real interfaces instead of guesses. `tasks/todo.md` holds the task checklist for the **active module only**. Completed modules stay in it, checked off, as history.

| Order | Module | Task ids | Plan | Milestone |
|---|---|---|---|---|
| 1 | platform | T1.x | [plan-platform.md](plan-platform.md) | — |
| 2 | telemetry | T2.x | _to be written after platform_ | — |
| 3 | sample-data | T3.x | _later_ | — |
| 4 | identity | T4.x | _later_ | `v0.1.0` |
| 5 | ingestion | T5.x | _later_ | `v0.2.0` |
| 6 | retrieval | T6.x | _later_ | `v0.3.0` |
| 7 | agent-workflow | T7.x | _later_ | `v0.4.0` |
| 8 | sessions | T8.x | _later_ | — |
| 9 | evaluation | T9.x | _later_ | `v0.5.0` |
| 10 | ui | T10.x | _later_ | `v0.6.0` → `v1.0.0` |

Task ids are `T<order>.<n>`. Order 2–4 (telemetry, sample-data, identity) have no dependency on each other and could run in parallel sessions after platform. Order 8–9 can too.

## Cross-cutting Architecture Decisions

- **Postgres host port 5433** (container 5432). The machine already runs a native PostgreSQL 17 on 5432.
- **Alembic is the single source of DB state.** Revision `0001_platform_baseline` creates the extensions (`vector`, `pg_trgm`, `citext`) and the six module schemas idempotently. This replaces the spec's "init SQL" because CI service containers can't mount init scripts. One mechanism serves local runs, CI and tests.
- **Model pulling is a Python CLI subcommand** (`platform pull-models`, using the Ollama HTTP `/api/pull`) instead of `scripts/pull-models.sh`, so it works on Windows without bash.
- **CPU-only torch wheels** (uv index `pytorch-cpu`) for sentence-transformers. This keeps the Docker image and CI small. The local MX550 GPU (2 GB) is too small to matter for these models.
- **Optional import-linter layers**: contracts list all 10 module packages up front, with not-yet-created ones marked optional, so the map is enforced from day one.

## Risks and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| `qwen2.5:7b` on CPU (GPU is a 2 GB MX550) is very slow: ~2–5 tok/s. That hurts ingestion tagging, the agent and evaluation | High | Benchmark at Checkpoint P2 (T1.8). If p50 latency for a 300-token structured response is > 30 s, ask to switch the default to `qwen2.5:3b-instruct` (smart) / `qwen2.5:1.5b-instruct` (fast). Tier names hide the swap |
| Small local models produce invalid JSON for structured output | High | JSON-schema `format` + Pydantic validation + one repair retry (spec). The contract suite has a structured-output case that must pass ≥ 9/10 runs |
| Heavy dependencies (torch, sentence-transformers) slow `uv sync`, CI and the Docker build | Med | CPU torch index, uv cache in CI, HF model cache volume, multi-stage Dockerfile |
| Native Windows dev vs Linux containers (paths, line endings) | Med | Line endings follow git defaults (user decision 2026-12-15: `core.autocrlf=true`, no `.gitattributes` override). All paths via `pathlib`. Scripts are Python, not bash, so CRLF in the working tree is harmless |
| CI can't run Ollama | Low | CI uses `LLM_PROVIDER=fake` (this doubles as the swap drill). The Ollama contract suite is marked `integration` + `requires_ollama` and runs locally |

## Git Plan for Platform

- Remote `origin` = `github.com/RathoreDevansh08/avathon-hiring-challenge`. **Ask the user for credentials before the first push** (planned at T1.0).
- Branches (each merged via PR before the next starts):
  1. `docs/spec/initial-specs`: T1.0
  2. `chore/platform/tooling`: T1.1–T1.2
  3. `feat/platform/infra-db`: T1.3–T1.5
  4. `feat/platform/llm`: T1.6–T1.8
  5. `feat/platform/local-models`: T1.9–T1.10
  6. `chore/platform/container-ci`: T1.11–T1.12

## Open Questions

1. `README.md` has uncommitted edits (+53 lines) that are yours. Should they go into the T1.0 docs commit, or do you want to commit them separately?
2. `uv` is not installed. OK to install it (`powershell -c "irm https://astral.sh/uv/install.ps1 | iex"`) and let it fetch Python 3.12? (Local Python is 3.13, and the spec pins 3.12.)
