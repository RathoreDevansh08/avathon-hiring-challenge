# AGENTS.md

Instructions for AI coding agents working in this repository. Humans: see [DEV-GUIDE.md](DEV-GUIDE.md).

## What this project is

An internal **Enterprise Knowledge Assistant** for Avathon: semantic/FTS document search plus a state-managed LangGraph agent that produces cited summaries, over a Postgres (pgvector + tsvector) and Neo4j knowledge graph, with a Streamlit UI. The LLM runs locally via Ollama by default. Read `README.md` for the original problem statement.

## Read before acting (in this order)

1. `CAPABILITY-MAP.md`: modules, dependency direction, build order, must-have vs stretch.
2. `spec/SPEC.md`: shared stack, commands, structure, code style, testing, boundaries.
3. `spec/SPEC-<module-id>.md` for the module you are touching, and **only** the provider modules' specs it depends on.
4. `tasks/plan-<module-id>.md` and `tasks/todo.md` for your current task.
5. `DEV-GUIDE.md` §3–4 before committing.

Do not load every spec at once. Load the one you need.

## Working rules

- **Spec first.** No code without an approved spec and a task in `tasks/todo.md`. If the task requires behavior the spec does not describe, stop and propose a spec edit.
- **One task at a time.** Finish, verify and commit before starting the next. Don't implement features no task asks for.
- **Respect module boundaries.** Edit only the module named in your task. Import other modules only via their public API (`knowledge_assistant.<module>` / `api.py`), and only modules listed under "Depends on". `uv run lint-imports` must pass.
- **TDD.** Write the failing test first. Unit tests use `FakeLLM` / `FakeEmbedder` / `FakeReranker` from `knowledge_assistant.platform`. Never call a live LLM outside `-m eval`.
- **Inject dependencies.** No global clients and no env reads outside `platform/settings.py`.
- **Security invariants (non-negotiable):**
  - ACL filtering lives inside SQL/Cypher via `AccessContext`, never as a post-filter.
  - The LLM only ever sees chunks the current user can access.
  - Public sessions never reveal answers or doc ids the viewer can't access.
  - No plaintext passwords, raw tokens or full document bodies in logs or telemetry.
  - The guardrail and HITL interrupts can't be bypassed except via the explicit `auto` mode.
- **Telemetry.** Every new LLM call goes through the instrumented client. Every new agent node records an `agent_steps` row. Every retrieval path is `@traced`.
- **Don't weaken the bar.** Never add `# noqa`, `# type: ignore`, `pytest.skip`/`xfail`, delete assertions, lower coverage or eval thresholds, or loosen import-linter contracts to get green. If you think one is justified, stop and ask.

## Verify before claiming done

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy src
uv run lint-imports
uv run pytest -m "not integration and not eval" --cov=knowledge_assistant
uv run pytest -m integration        # if you touched DB, graph, ingestion or agent checkpointing
```

Report actual results. If something fails or was skipped, say so with the output and don't summarize it as success.

## Version control

Follow DEV-GUIDE.md. In short:
- Branch: `<type>/<module-id>/<slug>`, from up-to-date `main`. Never commit to `main` directly.
- Commit: `<type>(<module-id>): <summary>` with `Task:` and `Spec:` trailers and the agent `Co-Authored-By:` trailer. One task per commit. Tests go in the same commit. Check the task off in `tasks/todo.md` in that commit.
- Commit or push only when the user asks or the active workflow step (e.g. `/agent-skills:build`) says to. Never `--no-verify`, never force-push shared branches, never rewrite merged history.
- **Before the first push to the remote, ask the user for credentials.** Never store credentials in files, remote URLs or git config.

## LLM provider

The default is local Ollama (free, open-source). A paid provider will replace it later. Keep that swap a config change:
- Use only `platform.get_llm()` and the tiers `smart`/`fast`. Never name a concrete model or import `ollama`/`anthropic`/`openai`/`langchain_ollama` outside `platform/llm/providers/`.
- Keep prompts provider-neutral and use structured output via `response_model`.

## Ask the user first

- Adding or upgrading dependencies.
- Changing a public API, a module boundary, another module's Postgres schema, or the capability map.
- Changing LLM/embedding/reranker models, chunking parameters, category hyperparameter bounds, prompts used by evaluation's judge, or golden queries.
- Regenerating the committed sample corpus.
- Anything that needs re-ingestion or invalidates eval baselines.
- Destructive operations: `docker compose down -v`, dropping tables, deleting data files.

## Never

- Commit `.env`, API keys, seed passwords or real-company data.
- Use string-built SQL/Cypher with user input.
- Edit an already-merged Alembic migration.
- Spawn sub-agents unless the user explicitly runs a multi-agent skill step.

## Useful pointers

| Need | Where |
|---|---|
| LLM / embedder / reranker clients + fakes | `src/knowledge_assistant/platform/` |
| ACL context | `identity.AccessContext` |
| Metadata fields + graph schema | `spec/DATA-MODEL.md` |
| Search contract | `spec/SPEC-retrieval.md` → Contract |
| Agent graph + HITL | `spec/SPEC-agent-workflow.md` |
| Metrics definitions | `spec/SPEC-evaluation.md` → Metrics |
| Fixture corpus for tests | `tests/fixtures/corpus/` (10 docs) |
