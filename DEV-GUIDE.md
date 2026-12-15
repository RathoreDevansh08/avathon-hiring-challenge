# Development Guide

How work moves from spec to merged code in this repo: version control, commits, reviews and releases. It applies to humans and AI agents alike (agents: see also [AGENTS.md](AGENTS.md)).

## 1. Workflow per unit of work

```
spec/SPEC-<module>.md ─→ tasks/plan-<module>.md ─→ tasks/todo.md ─→ branch ─→ TDD per task ─→ commit per task ─→ PR/merge ─→ tag
     (approved)          (approved)              (task ids)
```

1. **Spec**: the module spec is approved before any code is written. Behavior changes start by editing the spec (in the same PR as the code).
2. **Plan + tasks**: each task has an id `T<module-order>.<n>` (e.g. `T5.3` = retrieval, task 3), acceptance criteria, verify command and files. Tasks touch ≤ 5 files.
3. **Build**: one task at a time. Write a failing test, make it pass, refactor, and verify locally (§4). Then commit.
4. **Review**: self-review the diff (or `/agent-skills:review`) before merge.
5. **Merge + tag** at module milestones (§6).

## 2. Branching

- `main` is always releasable: green checks, demo runs. Nobody pushes directly to `main`.
- Short-lived branches cut from `main`, named `<type>/<module-id>/<short-slug>`:
  - `feat/retrieval/hybrid-rrf`, `fix/identity/lockout-reset`, `chore/platform/compose-healthchecks`, `docs/agent-workflow/hitl-diagram`, `test/evaluation/ndcg-cases`
- One branch per module slice (a few related tasks). Branches live for ≤ 2 days. Rebase on `main` before merging (`git pull --rebase origin main`).
- Cross-module changes (rare, and they need approval per spec/SPEC.md "Ask first") get their own branch: `refactor/cross/<slug>`.

## 3. Commits

**Format: Conventional Commits, with the module id as scope.**

```
<type>(<module-id>): <imperative summary, ≤ 72 chars>

<why this change, what it does at a high level; wrap at 100>

Task: T5.3
Spec: spec/SPEC-retrieval.md#behavior
Co-Authored-By: <agent trailer, if an AI agent authored or co-authored>
```

- Types: `feat`, `fix`, `refactor`, `perf`, `test`, `docs`, `chore`, `build`, `ci`. Breaking API change → `feat(retrieval)!:` plus a `BREAKING CHANGE:` footer.
- Scope is exactly one module id from CAPABILITY-MAP.md, or `repo` for root config, or `spec` for spec-only changes.
- Examples:
  - `feat(retrieval): fuse FTS and vector rankings with RRF`
  - `fix(sessions): hide public answers citing docs outside viewer ACL`
  - `docs(spec): clarify personal scope definition`

**Rules**
- **Atomic:** one task (or a coherent part of one) per commit. The commit includes its tests. Each commit builds and passes unit tests, so `git bisect` works.
- Never mix refactors with behavior changes. Never mix formatting churn with logic.
- Never commit: `.env`, secrets, model weights/caches (`~/.cache/huggingface`), `reports/` (except `reports/demo/`), DB dumps, notebooks with output.
- Do not commit with `--no-verify`. If a hook fails, fix the cause.
- Don't amend or force-push commits that are already pushed to a shared branch. On your own unmerged branch, `--force-with-lease` is fine.
- Migrations are committed with the code that needs them, named `NNNN_<module>_<change>.py`, and never edited after merge (add a new migration instead).

## 4. Local verification gate (before every commit)

Pre-commit runs ruff, ruff-format, mypy, detect-secrets and the file checks automatically. Before pushing or merging, also run:

```bash
uv run lint-imports
uv run pytest -m "not integration and not eval" --cov=knowledge_assistant
uv run pytest -m integration          # when the change touches DB/graph/agent checkpointing
uv run python -m knowledge_assistant.sample_data validate --root data   # when data/ changed
```

Run the eval suite (`pytest -m eval` + `evaluation run`) before merging changes to retrieval, the agent prompts/configs, chunking or embeddings, and paste the summary into the PR.

CI (GitHub Actions, see spec/SPEC-platform.md) re-runs the quality and integration jobs on every PR and on `main`. A red CI blocks the merge.

## 4a. Remote and pushing

- A GitHub remote exists. **Before the first push, the user must be asked for credentials.** Agents never guess, reuse or create credentials.
- Credentials live only in the OS credential manager / `gh auth`. Never in the repo, `.env.example`, remote URLs or git config.
- After the first push, push only feature branches. `main` changes arrive through PR merges.

## 5. Pull requests / merges

- Title follows the commit format. The description includes what changed and why, the spec section and task ids, the verification commands run with results, screenshots for UI changes, and eval deltas for quality-affecting changes.
- Size: aim for ≤ 400 changed lines excluding lockfile and data. Split larger work.
- Merge strategy: **rebase-merge** (keeps atomic task commits linear). Squash only for noisy fix-up branches.
- Delete the branch after merge.

## 6. Versioning and releases

- SemVer `0.MINOR.PATCH` until the demo. Tag a minor release when a build-order milestone completes:
  - `v0.1.0` platform + telemetry + identity + sample-data
  - `v0.2.0` ingestion
  - `v0.3.0` retrieval
  - `v0.4.0` agent-workflow
  - `v0.5.0` sessions + evaluation
  - `v0.6.0` ui → `v1.0.0` demo-ready (all must-haves, eval targets met)
- Annotated tags: `git tag -a v0.3.0 -m "retrieval: hybrid search with ACL, graph expansion, rerank"`.
- `CHANGELOG.md` follows Keep a Changelog. Update `## [Unreleased]` in each PR and move it under the version when tagging.
- Every release records the eval report for that tag in `reports/demo/<tag>.md` (from v0.3.0 on).

## 7. Architecture decisions

Record any significant or hard-to-reverse choice as an ADR in `docs/adr/NNNN-<slug>.md` (context, decision, alternatives, consequences). Expected early ADRs: 0001 Postgres for vector + FTS, 0002 Neo4j graph model, 0003 LangGraph + Postgres checkpointer for HITL, 0004 the category hyperparameter bounds.

## 8. Definition of Done (per task)

- [ ] Acceptance criteria from the task met; the test proving it exists and passes
- [ ] ruff, mypy, import-linter and unit tests green; integration tests green if relevant
- [ ] No new suppressions (`noqa`, `type: ignore`, `skip`) without a written reason approved in review
- [ ] Telemetry/logging added for new LLM calls, retrievals or agent nodes
- [ ] Spec and CHANGELOG updated if behavior or public API changed
- [ ] Task checked off in `tasks/todo.md` in the same commit
