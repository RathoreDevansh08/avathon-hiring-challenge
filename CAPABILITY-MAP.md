# Capability Map: Enterprise Knowledge Assistant

Status: **Approved** (2026-12-15)

This map is the index of modules. Module ids are stable — never rename them. Every spec, plan task, branch name and commit scope refers to a module by its id.

| Module id | Package | Responsibility | Depends on | Spec |
|---|---|---|---|---|
| `platform` | `knowledge_assistant.platform` | Docker Compose stack, settings, Postgres/Neo4j connections, Alembic migrations, LLM + embedding provider interfaces | — | [SPEC-platform.md](spec/SPEC-platform.md) |
| `telemetry` | `knowledge_assistant.telemetry` | Traces, LLM-call / retrieval / agent-step event tables, buffered writer, analytics views | platform | [SPEC-telemetry.md](spec/SPEC-telemetry.md) |
| `sample-data` | `knowledge_assistant.sample_data` | Synthetic corpus (categories a/b/c) + sidecar metadata, seed users / teams / access-items | platform | [SPEC-sample-data.md](spec/SPEC-sample-data.md) |
| `identity` | `knowledge_assistant.identity` | Username/password auth, auth sessions, user → access-item ACL, `AccessContext` | platform | [SPEC-identity.md](spec/SPEC-identity.md) |
| `ingestion` | `knowledge_assistant.ingestion` | Parse → chunk → embed (pgvector) → FTS (tsvector) → LLM metadata tags → Neo4j graph | platform, telemetry, sample-data | [SPEC-ingestion.md](spec/SPEC-ingestion.md) |
| `retrieval` | `knowledge_assistant.retrieval` | Semantic / FTS / hybrid search, filters, ACL enforcement, graph expansion, reranking | ingestion, identity, telemetry | [SPEC-retrieval.md](spec/SPEC-retrieval.md) |
| `agent-workflow` | `knowledge_assistant.agent_workflow` | LangGraph: guardrail → category router (a/b/c) → per-category agents with hyperparameter configs → merge + rerank → cited synthesis; HITL + checkpoints | retrieval, telemetry | [SPEC-agent-workflow.md](spec/SPEC-agent-workflow.md) |
| `sessions` | `knowledge_assistant.sessions` | Public/private search sessions, history, popular searches, session files | identity, agent-workflow | [SPEC-sessions.md](spec/SPEC-sessions.md) |
| `evaluation` | `knowledge_assistant.evaluation` | Golden queries (20+), runner, Precision@k / Recall@k / MRR / nDCG, faithfulness, refusal accuracy, reports | retrieval, agent-workflow, telemetry | [SPEC-evaluation.md](spec/SPEC-evaluation.md) |
| `ui` | `knowledge_assistant.ui` | Streamlit login + home page (history pane, filters, toggles, results, agent step viewer, HITL controls, file upload) | identity, sessions, agent-workflow, retrieval | [SPEC-ui.md](spec/SPEC-ui.md) |

**Shared data model:** [spec/DATA-MODEL.md](spec/DATA-MODEL.md) defines every searchable field and every graph node/relationship. It is produced by `sample-data`, stored by `ingestion`, queried by `retrieval`, filled from questions by `agent-workflow`, and measured by `evaluation`.

**Build order:** `platform` → `telemetry`, `sample-data`, `identity` → `ingestion` → `retrieval` → `agent-workflow` → `sessions`, `evaluation` → `ui`

Note: `ui` also calls `retrieval` directly for search without a summary (README flow: search first, summarize second). The dependency still points one way.

## Dependency rules

- Arrows point one way. A module imports only from modules listed in its "Depends on" column (transitively allowed via the public API only).
- Cross-module calls go through the provider module's public API (`<package>/api.py`, re-exported from `__init__.py`). Never import another module's internals.
- These rules are enforced in CI by `import-linter` contracts in `pyproject.toml`.

## Scope tiers

| Tier | Items |
|---|---|
| **Must-have** | Auth + ACL, ingestion (vector + FTS + graph), hybrid search with filters and ACL, category-routed agentic RAG with citations, HITL approve / edit / auto-approve, public/private sessions + history, evaluation (20+ queries) + telemetry |
| **Stretch** | Jump to any previous agent step and resume (time-travel), per-session file upload, popular public searches panel |
