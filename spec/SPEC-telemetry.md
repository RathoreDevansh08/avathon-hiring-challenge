# Spec: telemetry

Module id: `telemetry` · Package: `knowledge_assistant.telemetry` · Depends on: platform · Status: **Approved** (2026-12-15)

## Objective

Make every request traceable end to end and make model behavior measurable over time. A developer should be able to take one `trace_id` and see the query, the retrieval calls, every agent step, every LLM call (with tokens and latency), and the final answer. Telemetry must never break or noticeably slow the user's request.

## Requirements

### Tracing
- `trace_id` (UUID) is created per user action (search or agent run) and propagated via `contextvars`. `span_id`/`parent_span_id` are used for nesting.
- `with trace("agent.run", attrs={...}):` context manager and `@traced("retrieval.search")` decorator.
- `structlog` processors attach `trace_id`, `span_id`, `user_id`, `module` to every log line (JSON to stdout).
- If `LANGSMITH_API_KEY` is set, LangGraph/LangChain tracing to LangSmith is enabled as well, tagged with the same `trace_id`. The local tables are always written.

### Event tables (schema `telemetry`)

| Table | Key columns |
|---|---|
| `traces` | trace_id, name, user_id, session_id, started_at, ended_at, status, attrs jsonb |
| `llm_calls` | id, trace_id, span_id, module, node, provider, model, tier, temperature, max_tokens, input_tokens, output_tokens, latency_ms, status, error, prompt_hash, prompt_text (nullable; only if `TELEMETRY_STORE_PROMPTS`), response_text (same rule), created_at |
| `retrieval_events` | id, trace_id, query, mode, filters jsonb, k, graph_expand, rerank, returned_doc_ids text[], scores real[], latency_ms_by_stage jsonb, created_at |
| `agent_steps` | id, trace_id, thread_id, checkpoint_id, node, category, hyperparams jsonb, input_summary jsonb, output_summary jsonb, review_action (auto/approved/edited/rejected/rewound), latency_ms, created_at |
| `feedback` | id, trace_id, user_id, rating (-1/1), comment, created_at |

Analytics views: `v_llm_usage_daily` (calls, tokens, p50/p95 latency by model and module), `v_retrieval_latency` (p50/p95 by mode), `v_agent_review_actions` (how often users edit or reject per node), `v_error_rate`.

### Writer
- `TelemetrySink` with an in-memory bounded buffer (max 10 000 events). A background thread flushes in batches every 2 s or every 100 events, whichever comes first, and on process exit (`atexit`).
- Buffer full → drop the oldest events and increment a `dropped_events` counter that gets logged. DB down → log a warning once per minute, keep buffering, never raise into callers.
- `InstrumentedLLMClient(LLMClient)` wraps any `LLMClient` and records `llm_calls` automatically. `platform.get_llm()` is wrapped at app composition time, so modules can't forget it.

### Public API
`trace`, `traced`, `current_trace_id()`, `record_retrieval(...)`, `record_agent_step(...)`, `record_feedback(...)`, `InstrumentedLLMClient`, `get_sink()`, `flush(timeout_s)`.

## Success Criteria

- [ ] One agent run produces one `traces` row, ≥ 1 `retrieval_events` row, one `agent_steps` row per executed node, and one `llm_calls` row per LLM call, all sharing the `trace_id`.
- [ ] With Postgres stopped, a search still returns results. Events are flushed after Postgres comes back (within buffer limits).
- [ ] Recording overhead is < 2 ms p95 per event on the request path (the buffer append). Measured by a unit benchmark.
- [ ] With `TELEMETRY_STORE_PROMPTS=false`, no prompt/response text is persisted (only the hash). Covered by a test.
- [ ] Analytics views return rows after the evaluation suite runs.

## Boundaries (module-specific)

- Never: log raw passwords, tokens, or full document bodies. Never let a telemetry exception propagate.
- Ask first: storing prompt text by default.
