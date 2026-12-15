# Spec: Enterprise Knowledge Assistant (project-wide)

Status: **Approved** (2026-12-15)

This file holds what every module shares: objective, tech stack, commands, structure, code style, testing and boundaries. Module-specific requirements live in `SPEC-<module-id>.md` (see [CAPABILITY-MAP.md](../CAPABILITY-MAP.md)). Document metadata, search fields and the knowledge-graph schema live in [DATA-MODEL.md](DATA-MODEL.md). If the two disagree, the module spec wins for its own module. Fix the conflict here too.

## Objective

Internal users at a company with lots of unstructured content need to:

1. **Find documents**: get a filtered list of documents for a semantic or full-text query, restricted to what they are allowed to see.
2. **Get answers**: get a summarized answer with citations, produced by a state-managed agentic workflow that the user can inspect, approve, edit and rewind.

Content falls into three categories:

| Category | Code | Sources |
|---|---|---|
| Collaboration | `a` / `collaboration` | Email threads (summarized), Teams channels, meeting summaries |
| Enterprise | `b` / `enterprise` | Contracts, SOPs, reports, design docs |
| Knowledge repositories | `c` / `knowledge` | GitHub (READMEs, issues, PRs), SharePoint, Confluence |

**Users**: internal employees (about 12 seeded users across 4 teams for the demo). Each user has access to specific access-items (email groups, channels, meetings, repos, folders, spaces).

**Success overall**: a live demo where a user logs in, runs filtered FTS and semantic searches, generates a cited summary through the agent flow with HITL steps, and the evaluation report shows retrieval and RAG quality metrics from 20+ golden queries. See per-module success criteria.

## Tech Stack

| Concern | Choice |
|---|---|
| Language | Python 3.12 |
| Package / env manager | `uv` (lockfile committed) |
| UI | Streamlit ≥ 1.40 |
| Agent orchestration | LangGraph ≥ 0.2 (+ `langgraph-checkpoint-postgres`), optional LangSmith tracing |
| LLM | Behind the `LLMClient` interface, so the provider is a config change rather than a code change. **Default: Ollama (free, open-source, local)**, `smart` tier = `qwen2.5:7b-instruct`, `fast` tier = `llama3.2:3b`. A paid provider (e.g. Anthropic) is added later as another `LLMClient` implementation and chosen via `LLM_PROVIDER` in `.env` |
| Embeddings | Local `sentence-transformers`, `BAAI/bge-small-en-v1.5` (384-dim) |
| Reranker | Local cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Relational / vector / FTS | PostgreSQL 16 with `pgvector` (HNSW) and `tsvector` (GIN) |
| Graph | Neo4j 5 Community |
| DB access | SQLAlchemy 2.0 (Core + typed ORM), `psycopg` 3, Alembic migrations |
| Models / validation | Pydantic v2, `pydantic-settings` |
| Auth hashing | `argon2-cffi` |
| Logging | `structlog` (JSON), every line carries `trace_id` |
| Quality tooling | `ruff` (lint + format), `mypy --strict` on `src/`, `import-linter`, `pytest`, `pytest-cov`, `pre-commit` |
| Runtime | Docker Compose (`postgres`, `neo4j`, `ollama`, `app`). GPU passthrough for `ollama` is optional and CPU works, just slower |
| CI | GitHub Actions (`.github/workflows/ci.yml`) mirroring the local quality gate |

## Commands

```bash
# Setup
uv sync                                                   # install deps (incl. dev)
cp .env.example .env                                      # defaults work as-is for the local Ollama setup
uv run pre-commit install                                 # git hooks

# Infrastructure
docker compose up -d postgres neo4j ollama                # start backing services
docker compose exec ollama ollama pull qwen2.5:7b-instruct
docker compose exec ollama ollama pull llama3.2:3b        # one-time model downloads
docker compose up --build                                 # full stack incl. app on :8501
docker compose down -v                                    # stop + wipe volumes

# Database
uv run alembic upgrade head                               # apply migrations
uv run alembic revision -m "<module>: <change>"           # new migration
uv run python -m knowledge_assistant.platform check       # health check: PG, pgvector, Neo4j, LLM, embedder

# Data
uv run python -m knowledge_assistant.sample_data validate --root data                 # check committed corpus
uv run python -m knowledge_assistant.identity seed --from data/seed                   # load users/teams/ACL
uv run python -m knowledge_assistant.ingestion run --source data/raw [--force]        # build vector/FTS/graph

# App
uv run streamlit run src/knowledge_assistant/ui/app.py

# Quality
uv run ruff check . --fix && uv run ruff format .
uv run mypy src
uv run lint-imports                                       # enforce capability-map dependencies
uv run pytest -m "not integration and not eval" --cov=knowledge_assistant --cov-report=term-missing
uv run pytest -m integration                              # needs compose services up
uv run pytest -m eval                                     # live LLM; costs money; on demand

# Evaluation / demo
uv run python -m knowledge_assistant.evaluation run --suite eval/golden_queries.yaml --k 5 --k 10
uv run python -m knowledge_assistant.evaluation report --run latest --out reports/
```

## Project Structure

```
.
├── AGENTS.md  CLAUDE.md  DEV-GUIDE.md  CAPABILITY-MAP.md  CHANGELOG.md  README.md
├── spec/                       → SPEC.md (project-wide) + SPEC-<module-id>.md
├── docker-compose.yml  Dockerfile  .env.example  pyproject.toml  uv.lock  alembic.ini
├── migrations/                  → Alembic env + versions (NNNN_<module>_<change>.py)
├── src/knowledge_assistant/
│   ├── platform/                → settings, db, neo4j, llm, embeddings, health check
│   ├── telemetry/
│   ├── sample_data/
│   ├── identity/
│   ├── ingestion/
│   ├── retrieval/
│   ├── agent_workflow/
│   ├── sessions/
│   ├── evaluation/
│   └── ui/                      → app.py, pages/, components/
├── data/
│   ├── seed/                    → users.yaml, teams.yaml, access_items.yaml
│   └── raw/{collaboration,enterprise,knowledge}/<source>/…  (+ *.meta.json sidecars)
├── eval/                        → golden_queries.yaml, out_of_scope.yaml, judge prompts
├── reports/                     → generated eval reports (git-ignored except demo snapshot)
├── tests/
│   ├── unit/<module>/           → no external services; fakes for LLM/embedder/DB where needed
│   ├── integration/<module>/    → real Postgres/Neo4j via compose
│   └── eval/                    → live-LLM tests (marker: eval)
├── docs/adr/                    → NNNN-title.md architecture decision records
└── tasks/                       → plan.md, todo.md (per-module plans: plan-<module>.md)
```

Every module package has this layout:

```
<module>/
├── __init__.py     → re-exports the public API only
├── api.py          → public functions/classes other modules may call
├── models.py       → Pydantic models crossing the boundary
├── repository.py   → SQL / Cypher (only place touching the DB for this module)
├── service.py      → business logic (pure where possible)
└── __main__.py     → CLI entry (if the module has commands)
```

**Postgres ownership:** each module owns one Postgres schema and no other module writes to it: `identity`, `docs` (ingestion), `telemetry`, `sessions`, `eval`, `agent` (LangGraph checkpoints).

## Code Style

- Type hints everywhere, `mypy --strict` clean. Pydantic models at module boundaries, plain dataclasses or pure functions inside.
- Dependencies are injected (constructor or function args). No module-level DB connections or global clients. `platform` provides factories.
- No I/O in `service.py` pure functions (scoring, fusion, metrics, routing rules) so they are unit-testable without services.
- Every LLM call goes through `platform.llm.LLMClient` and is recorded by `telemetry`.
- Errors: raise module-specific exceptions (`RetrievalError`, `AuthError`…), and never swallow them silently. The UI turns them into user-safe messages.
- Naming: `snake_case` functions/modules, `PascalCase` classes, `UPPER_SNAKE` constants. Names say what a thing *is* (`accessible_item_ids`, not `get_data`).
- Ruff defaults + `I` (isort), `B`, `UP`, `S` (bandit), `SIM`, line length 100.

```python
# src/knowledge_assistant/retrieval/service.py
from collections.abc import Sequence

RRF_K = 60


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], *, k: int = RRF_K
) -> list[tuple[str, float]]:
    """Fuse ranked doc-id lists; higher score = better. Pure, deterministic."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
```

## Testing Strategy

| Level | Marker | Scope | Dependencies |
|---|---|---|---|
| Unit | (none) | Pure logic: fusion, filters → SQL builder, ACL rules, chunking, routing, hyperparameter bounds, metrics, password policy | `FakeLLM`, `FakeEmbedder` (deterministic hash vectors), no network |
| Integration | `integration` | Repositories, migrations, ingestion end-to-end on a 10-doc fixture corpus, retrieval ACL, LangGraph checkpoint/resume | Compose Postgres + Neo4j, fake LLM |
| Eval | `eval` | Golden-query suite with the live LLM; produces metrics, not pass/fail except thresholds in SPEC-evaluation | Full stack + API key |
| UI | (none) | Streamlit `AppTest` smoke tests for login and search flows | Module APIs stubbed |

- TDD: write the failing test first for each task (see `agent-skills:test-driven-development`).
- Coverage: ≥ 80% line coverage on unit-testable code (`service.py`, `models.py`). The UI and `__main__` are excluded. The coverage floor is never lowered.
- Security invariants have dedicated tests: ACL (no user ever receives a doc outside their access-items), the public-session leak test, and password hashes never logged.
- Tests are deterministic: fixed seeds, fake clock where time matters, no reliance on live LLM in unit/integration.

## Boundaries

**Always**
- Follow the build order and module boundaries in CAPABILITY-MAP.md. Call other modules only through their public `api.py`.
- Run `ruff`, `mypy`, `lint-imports`, unit tests before every commit (pre-commit enforces most of it).
- Enforce the ACL inside queries (SQL `WHERE` / Cypher), never by filtering results afterwards in the UI.
- Record every LLM call, retrieval and agent step in telemetry with a `trace_id`.
- Update the relevant spec before changing behavior it describes.
- Follow [DEV-GUIDE.md](../DEV-GUIDE.md) for branches, commits and releases.

**Ask first**
- Adding a dependency not listed in Tech Stack (e.g. `ragas`, `langchain-community` loaders).
- Changing a module boundary, dependency direction, public API signature, or a Postgres schema owned by another module.
- Changing the LLM provider/model defaults, the embedding model (requires re-ingestion), or the hyperparameter bounds per category.
- Lowering any threshold (coverage, eval targets, latency budgets).
- Regenerating the committed sample corpus or golden queries (it invalidates eval comparability).

**Never**
- Commit secrets (`.env`, API keys) or real company data.
- Store plaintext passwords or log password/token values. Do not log full document bodies or prompts at INFO level.
- Bypass the ACL, the scope guardrail, or HITL interrupts in non-test code.
- Add `# type: ignore`, `# noqa`, skipped tests, or deleted assertions to get CI green without approval.
- Push directly to `main` or rewrite published history.
- Push to the remote for the first time without asking the user for credentials. Never store credentials in the repo, `.env.example` or git config.

## Success Criteria (project)

1. `docker compose up --build` on a clean machine and the documented commands give a working app at `http://localhost:8501`.
2. All module success criteria pass (see module specs).
3. The evaluation report covers at least 20 in-scope + 10 out-of-scope queries and meets the targets in SPEC-evaluation.md.
4. CI-equivalent locally: ruff, mypy, import-linter and unit + integration tests are green. Coverage is ≥ 80%.

## Resolved Decisions (2026-12-15)

1. **LLM provider**: free, open-source and local (Ollama) for now. The provider is pluggable through `LLMClient` + `LLM_PROVIDER`, so a paid subscription can replace it later for the demo with no changes outside `platform`.
2. **Company name** in the sample corpus: **Avathon**. People, vendors and customers in the corpus stay fictional.
3. **Remote / CI**: a GitHub remote exists. CI goes in GitHub Actions. **Ask the user for credentials before the first push.**
4. **Evaluation targets**: accepted as written in SPEC-evaluation.md.

## Open Questions

None.
