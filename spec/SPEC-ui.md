# Spec: ui

Module id: `ui` · Package: `knowledge_assistant.ui` · Depends on: identity, sessions, agent-workflow, retrieval · Status: **Approved** (2026-12-15)

## Objective

A Streamlit front end for internal users: log in, search with filters, optionally generate a cited summary through the agent workflow, and steer each agent step. The UI is a thin layer. It holds no SQL or Cypher and makes no LLM calls; it renders the module APIs.

## Pages

### 1. Login (`app.py` gate)
- Username + password form → `identity.authenticate`. The token is stored in `st.session_state`. Errors stay generic and lockouts get a clear message.
- Every page calls `resolve_session(token)` first. An expired session redirects to login.

### 2. Home
**Left pane (sidebar)**
- "New session" button (shows Private/Public choice in the main pane).
- **My history**: the user's sessions (title, date, visibility badge) with infinite scroll. Clicking one loads it.
- **Public**: recent public sessions, and **Popular searches** (stretch), clickable to prefill the query.
- User badge + logout.

**Main pane**
- Filter bar (primary, from the README): Author, Date range, Scope (Global / Team / Personal), File format, Category. Options and counts come from `list_filter_options` (visible docs only).
- **More filters** (expander), one control per `SearchFilters` field:
  - Person + role (e.g. "Rahul · attended")
  - Date kind (event / effective / expiry / due…)
  - Doc type (sub_type)
  - Container (channel / repo / space / series)
  - Team, Project / Organization / System, Topic, Speaker
  - Status attributes for the selected doc type, Sensitivity, Latest version only
  - Related to doc (+ link types, hops)
- Filters that `understand_query` extracts from the question appear as removable chips with the same controls, so typed and clicked filters are the same thing.
- Toggles: **Public / Private** (for a new session; owner can change later) and **Semantic / FTS** (with "Hybrid" as an advanced option and the default for the agent).
- Query input → **Search** → ranked document list:
  - title (links to `source_url`), sub_type/source/format chips
  - people by role ("organizer Priya · 4 attendees"), `event_at`, container, topics/entities chips
  - highlighted snippet and a score explainer ("matched: text + semantic + graph via Voltix ← PARTY ← contract")
  - **Related** expander per result, showing the doc's thread/series neighbors and linked docs (`related_docs`, 1 hop), each clickable to pivot the search
- Relational answers (people, decisions, action items, timelines) render as tables or timelines, with each row linking to its source doc.
- **Generate summary** button → starts an agent run over the current results (`candidate_doc_ids`) or the whole accessible corpus (checkbox).
- **Agent panel**:
  - Auto-approve toggle.
  - Step timeline (guardrail → understand → configs → category agents → merge → synthesize → verify) with status icons, duration and an expander with intermediate output (rewritten query, chosen categories, per-category hyperparameters, findings, sources).
  - At an interrupt: **Approve**, **Edit** (structured form for that step's editable fields, e.g. categories/filters, pin or drop sources, answer text), **Regenerate with instruction**.
  - **Jump to step** (stretch): pick an earlier step → edit → resume. Branches are shown as versions.
  - Final answer with clickable `[n]` citations that open the source chunk (title, section, quote) and a faithfulness badge. 👍/👎 feedback → telemetry.
- **Add file** (stretch): an uploader (pdf/docx/md/txt ≤ 10 MB) → `ingest_upload`. Uploaded files appear as a chip, and a toggle limits the search to "session files only".

### UX rules
- Long operations show progress (`st.status`) and never freeze the page. The agent runs step by step, and the UI polls `get_run` and renders each step as it completes.
- Errors show a user-safe message plus a `trace_id` for support. No stack traces.
- Session state keys are namespaced (`ka.*`). All widgets have stable `key`s.

## Success Criteria

- [ ] `AppTest` smoke tests: login success/failure, search renders results, summary flow reaches HITL#1 with stubbed APIs.
- [ ] Manual demo script (`docs/demo-script.md`) runs end to end: login as two users, show the ACL difference, FTS vs semantic, filters, manual HITL with an edit, auto-approve, revisit history, public session viewed by the restricted user.
- [ ] No module outside `ui` imports `streamlit` (import-linter).
- [ ] The page usably renders at 1280×720.

## Boundaries (module-specific)

- Never: query databases or call the LLM directly from the UI. Never store the password in session state.
- Ask first: replacing Streamlit or adding a separate API server (FastAPI). This would be the scalability path, so it goes in an ADR if pursued.
