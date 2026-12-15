# Spec: agent-workflow

Module id: `agent-workflow` · Package: `knowledge_assistant.agent_workflow` · Depends on: retrieval, telemetry · Status: **Approved** (2026-12-15)

## Objective

Answer a user's question with a summarized, cited response produced by a **state-managed LangGraph workflow**. The workflow routes the query to category-specialist agents (collaboration / enterprise / knowledge). A config agent tunes each specialist's hyperparameters to the sensitivity of its document type. The results are collected, reranked and synthesized. Users can watch each step, approve or edit it (or auto-approve), and, as a stretch goal, rewind to any earlier step and resume.

## Graph

```
START → guardrail ──(out of scope)──→ refuse → END
            │
            ▼
      understand_query  ⏸ HITL#1 (plan: rewritten query, categories, filters)
            │
            ▼
      select_configs              (per-category hyperparameters, bounded)
            │  fan-out via Send()
   ┌────────┼─────────┐
   ▼        ▼         ▼
collab   enterprise  knowledge    (each: retrieve_chunks → extract cited findings)
   └────────┼─────────┘
            ▼
      merge_rerank      ⏸ HITL#2 (sources: user can drop/pin docs)
            ▼
      synthesize
            ▼
      verify            (faithfulness self-check; ≤1 revision loop back to synthesize)
            ▼          ⏸ HITL#3 (answer: approve / edit / regenerate with instruction)
           END
```

### State (`AgentState`, Pydantic, persisted per checkpoint)
`thread_id, trace_id, user (AccessContext), query, rewritten_query, filters, candidate_doc_ids, categories: list[Category], configs: dict[Category, CategoryConfig], findings: dict[Category, list[Finding]], merged_chunks: list[ChunkRef], pinned_doc_ids, excluded_doc_ids, draft_answer, citations: list[Citation], verification: {faithfulness, unsupported_claims[]}, hitl_mode: "manual"|"auto", revision_count, status, refusal_reason`.

### Nodes
1. **guardrail** (fast tier, temperature 0): classifies the query as `in_scope | out_of_scope | unsafe` for professional use (work topics about the company's documents, processes, projects). Out-of-scope or unsafe → `refuse` with a polite reason. A rule pre-filter catches obvious cases (prompt-injection markers, requests for personal data about colleagues) without an LLM call.
2. **understand_query** (smart tier, temperature 0): rewrites the query and turns natural language into a **structured `SearchFilters`** ([SPEC-retrieval](SPEC-retrieval.md#contract), [DATA-MODEL §8](DATA-MODEL.md#8-what-users-can-ask--how-its-answered)).
   - It extracts people *with roles* ("from Priya" → sender, "Rahul attended" → attendee, "assigned to me" → assignee) and dates *with kinds* ("expiring before June" → expiry). Relative dates are resolved against today.
   - It also extracts sub_types, containers ("#grid-ops"), entities, topics, attribute predicates ("open PRs", "active SOPs"), `latest_only`, and `related` ("everything related to the Voltix contract").
   - Names go through `retrieval.resolve_mentions`, so filters only ever hold canonical ids. Unresolved names stay in the free-text query.
   - It classifies the **question shape**:
     - `lookup`: find and summarize documents
     - `relational`: who / what is linked / decisions / action items / timeline
     - `mixed`
   - It decides which categories are relevant (1–3).
   - It must not widen user-set filters. Extracted filters are shown at HITL#1 as editable chips.
3. **select_configs**: the config agent picks a `CategoryConfig` per category within hard bounds:

   | Category | temperature | k | rerank threshold | graph_expand | answer style |
   |---|---|---|---|---|---|
   | collaboration | 0.2–0.5 (default 0.4) | 8–16 (12) | low (0.0) | on | gist; who said what, when |
   | enterprise | **0.0** (fixed) | 4–8 (6) | high (≥ 0.3) | off by default | precise; quote clauses verbatim; cite every sentence |
   | knowledge | 0.0–0.3 (0.2) | 6–12 (8) | medium (0.15) | on | technical; include paths/links/snippets |

   The agent may adjust within bounds based on the query (e.g. "exact notice period" → smaller k). Values outside the bounds are clamped in code and the clamping is logged.
4. **category agents** (run in parallel): `retrieve_chunks(mode="hybrid", filters ∧ category, config)`. For `relational`/`mixed` questions, the agent also calls the allow-listed `retrieval.graph_query` templates and `list_action_items` / `list_decisions`, with at most 3 graph calls per agent and parameters validated against the template schema. The returned docs' chunks join the context, and the graph paths and outcome nodes are kept as structured evidence. The LLM then extracts `Finding{claim, chunk_ids | graph_evidence, confidence}` from that evidence only.
5. **merge_rerank**: unions findings and chunks, dedupes by chunk, cross-encoder reranks against the rewritten query, applies pins/exclusions, and keeps the top N (default 12).
6. **synthesize** (smart tier, temperature = min over the used categories): answers only from the merged chunks with `[n]` markers mapped to `Citation{n, doc_id, chunk_id, title, quote}`. It says "not found in accessible documents" when the context is insufficient.
7. **verify** (fast tier): splits the answer into claims and checks each against its cited chunks. Faithfulness below 0.8 → one revision with the unsupported claims listed. If it still fails, the answer is flagged in the UI.

### HITL and state management
- Checkpointer: `PostgresSaver` (`langgraph-checkpoint-postgres`) in schema `agent`. `thread_id` = session query id, so state survives app restarts.
- `manual` mode: `interrupt()` at HITL#1–3 with a payload for the UI. Resume via `Command(resume={"action": "approve"|"edit"|"reject", "patch": {...}, "instruction": str|None})`. Edits are validated against the state schema. The user can't edit `user`/ACL fields.
- `auto` mode: no interrupts. Every step is still recorded and visible afterwards.
- **Rewind (stretch):** `list_steps(thread_id)` returns checkpoints (node, timestamp, summary). `rewind(thread_id, checkpoint_id, patch)` calls `update_state` on that checkpoint and resumes, which forks a new branch. The original history is kept.
- Every node writes an `agent_steps` row (hyperparams, summaries, review action).

### Public API
`start_run(req: AgentRequest, ctx, hitl_mode) -> RunStatus`, `resume(thread_id, ctx, command) -> RunStatus`, `get_run(thread_id, ctx) -> RunView`, `list_steps(thread_id, ctx)`, `rewind(thread_id, checkpoint_id, ctx, patch)`. The `RunStatus` / `RunView` models are what the UI renders. All APIs check that `ctx.user_id` owns the thread.

## Success Criteria

- [ ] With the fake LLM, a manual run stops at HITL#1, resumes through all three interrupts and ends with a cited answer. In auto mode it runs straight through (unit/integration).
- [ ] Kill and restart the process between HITL#1 and HITL#2 → `resume` continues from the persisted checkpoint.
- [ ] Enterprise answers always use temperature 0. Out-of-bounds config proposals are clamped (unit test).
- [ ] Every `[n]` in an answer maps to a chunk the user can access. Unsupported citations fail verification.
- [ ] Out-of-scope probe set: ≥ 90% refused. In-scope golden set: ≤ 5% false refusals (measured in evaluation).
- [ ] p95 end-to-end auto-mode latency < 25 s on golden queries with a GPU-backed or hosted LLM. On CPU-only local Ollama, latency is recorded in the eval report but not gated.
- [ ] Prompts are provider-neutral: they use tiers only and rely on structured output through `LLMClient`, with no provider-specific tags or features. Switching `LLM_PROVIDER` needs no prompt edits.
- [ ] (Stretch) Rewind to HITL#1, change the categories, resume → a new answer, with the old branch still listable.

## Boundaries (module-specific)

- Never: let the LLM see chunks outside the user's ACL. Never let a state patch change `user` or bypass the guardrail. Never use an unbounded agent loop (max 1 revision, max 25 graph steps).
- Ask first: adding tools beyond the retrieval API (web search, code execution), adding graph templates, or changing the category bounds table.
- Never: let the LLM generate Cypher or SQL.
