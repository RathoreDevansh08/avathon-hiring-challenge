# Spec: sessions

Module id: `sessions` · Package: `knowledge_assistant.sessions` · Depends on: identity, agent-workflow · Status: **Approved** (2026-12-15)

## Objective

Persist each user's search sessions so they can continue earlier work. Users can share sessions publicly, and everyone can see popular public searches. **Public visibility never weakens the ACL**: a viewer only sees results and answers built from documents they could access themselves.

## Requirements

### Data (schema `sessions`)
- `search_sessions(id uuid, owner_user_id, title, visibility enum(private, public), created_at, updated_at, archived_at)`. The title is derived from the first query and can be edited.
- `session_queries(id uuid, session_id, ord, query, mode, filters jsonb, result_doc_ids text[], agent_thread_id null, answer_text null, citation_doc_ids text[], created_at)`
- `session_files(id, session_id, doc_id, filename, uploaded_by, uploaded_at)` (stretch, via `ingestion.ingest_upload`)
- `mv_popular_searches`: a materialized view of normalized query text (lowercased, whitespace-collapsed) from public sessions in the last 30 days, with count and last_used. It is refreshed every 10 min or on demand.

### Behavior
- `create_session(ctx, visibility)`, `rename`, `set_visibility`, `archive`. Only the owner may change a session.
- `record_search(session_id, ctx, request, results)` and `record_answer(session_query_id, run_view)`. Writes happen after the search/agent returns.
- `list_history(ctx, limit, cursor)`: the user's own sessions, newest first, keyset pagination.
- `list_public(ctx, limit, cursor)`: public sessions from everyone.
- `get_session(session_id, ctx) -> SessionView`:
  - Private sessions are visible to the owner only. Others get `NotFound` (not `Forbidden`, to avoid leaking existence).
  - Public sessions as a non-owner: queries and filters are shown. `result_doc_ids` are intersected with the viewer's ACL. An `answer_text` is shown only if **all** `citation_doc_ids` are accessible to the viewer. Otherwise it is hidden with "Re-run to see results from documents you can access".
- `popular_searches(limit=10)` returns query text and count only (no results).
- Continuing a session loads its last filters/mode into the UI and appends new queries to the same session.

### Public API
The functions above plus `SessionView`, `SessionSummary`, `PopularSearch` models.

## Success Criteria

- [ ] **Leak test:** user A (full access) creates a public session whose answer cites a restricted doc. Restricted user B sees the query but neither the answer nor the restricted doc id.
- [ ] B fetching A's private session id → `NotFound`.
- [ ] History pagination is stable while new sessions are inserted.
- [ ] Popular searches aggregate case/whitespace variants of the same query.

## Boundaries (module-specific)

- Never: return another user's private session data, or cached answers to viewers lacking access to every cited doc.
