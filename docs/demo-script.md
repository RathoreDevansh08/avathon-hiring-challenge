# Demo script: Enterprise Knowledge Assistant UI

A 15-minute walk-through of every user-facing capability. It runs against the committed sample corpus
(company **Avathon**, fictional people). Run it top to bottom; each step says what to click and
what you should see.

## 0. Setup (before the audience arrives)

```bash
docker compose up -d postgres neo4j          # backing services
uv run alembic upgrade head
export SEED_USER_PASSWORD='<your-demo-password>'   # read from the shell, not from .env
uv run python -m knowledge_assistant.identity seed --from data/seed
uv run python -m knowledge_assistant.ingestion run --source data/raw
uv run streamlit run src/knowledge_assistant/ui/app.py      # http://localhost:8501
```

- The demo password for seeded users is the `SEED_USER_PASSWORD` you exported before seeding.
  The seed CLI reads it from the shell environment only; it is never written in the repo.
- Pick two users from `data/seed/users.yaml`:
  - **User A (full access)**: a Legal & Procurement or Grid Ops member with access to the
    contracts folder (e.g. `priya.nair`).
  - **User B (restricted)**: the contractor without legal access listed as restricted in
    `data/seed/user_access.yaml`.
- Use two browser profiles (or one normal and one private window), so both users stay signed in.
- Set the browser window to at least 1280×720.

## 1. Login and the session gate

1. Open the app as **User A**. The login page appears.
2. Enter a wrong password. You see *"Invalid username or password."* with a trace id. The message
   is the same for an unknown username.
3. *(Optional)* Fail five times as a throwaway user. The page shows the lockout message. Point out
   that it doesn't reveal whether the user exists.
4. Sign in correctly. The sidebar shows the user badge (name, username, team) and **Log out**.
   Point out that only an opaque session token is kept and the password field is cleared.

## 2. Search: FTS vs semantic

1. Type `Voltix renewal notice period` and keep the mode on **Semantic**. Click **Search**.
   - The result cards show the title (a link to the source), type/source/format/category chips,
     people by role (e.g. *owner Priya*), date, container, topic and entity chips, the
     highlighted snippet, and the score explainer (*matched: semantic 0.81 …*).
2. Switch to **Full text** and search again. Ranking changes: exact-term matches rise and the
   explainer now shows `text` scores.
3. Open **More filters → Search engine (advanced)** and tick **Hybrid mode**. Search again. The
   explainer now combines `text + semantic + graph via …` (e.g.
   *Voltix ← PARTY ← ENT-CON-003 ← DISCUSSES ← COL-TMS-017*).

## 3. Filters

1. Primary bar: pick **Author** = Priya, a **Date range** in 2026, **Scope** = Team,
   **File format** = pdf and **Category** = Enterprise. Search. Every active filter appears as a
   removable chip above the results. Remove one chip; the search reruns without it.
2. **More filters**:
   - Doc type = `contract`. The status attributes for contracts appear. Set
     `contract.status = active`.
   - Date kind = `expiry`, with the range ending 2026-06-01. This answers *"contracts expiring
     before June"*.
   - Person = Rahul, role = `attendee`, Doc type = `meeting`, Project/Org/System = Voltix. This
     answers *"meetings Rahul attended about Voltix"*.
   - Related to doc = `ENT-CON-003`, hops = 2. This answers *"everything related to the Voltix
     contract"*.
   - Show **Latest version only** and **Sensitivity** as well.
3. On a result card, open **Related → Show related documents**. Thread, series and linked docs
   appear with their graph paths. Click **Pivot** on one: the search reruns around that document.
4. Click **Clear all filters**.

## 4. ACL difference (two users, same query)

1. As **User A**, search `Voltix contract termination clause` (Hybrid). Note the contract
   (`ENT-CON-003`) and its related legal emails in the results.
2. In the second window, sign in as **User B (restricted)** and run the same search. The legal
   documents are **absent**, and the filter options (Author, Category counts…) only count what
   User B can see. The ACL is applied inside the queries, not by the UI.

## 5. Summary with manual review (HITL) and an edit

1. As **User A**, with the results from step 4 on screen, leave **Auto-approve** off and click
   **Generate summary**. The result list becomes the candidate set. Tick *Use my whole accessible
   corpus* to search beyond it.
2. The step timeline shows ✅ Scope guardrail, ✅ Understand query, then ⏸️ **Review the plan**.
   Expand a step to see its intermediate output (rewritten query, chosen categories).
3. **Edit** tab: change the rewritten query, remove a category, and remove one of the extracted
   filter chips (✕). Mention **Edit these in the filter bar**: the agent's filters load into the
   same controls as the typed ones. Click **Apply edits and continue**.
4. The run continues: Configure category agents → the selected category agents → Merge + rerank,
   then ⏸️ **Review the sources**. Pin one document and drop another, then continue.
5. ⏸️ **Review the draft answer**: open **Regenerate**, type *"keep it to three bullets and
   mention the notice period"* and click **Regenerate**.
6. Approve the final draft. The answer appears with:
   - a **faithfulness badge**, and any unsupported claims,
   - citation buttons `[1] [2] …`. Click one to see the source title, doc id and the quote.
   - For relational questions (people, decisions, action items), tables or a timeline.
7. Click 👍. This sends feedback to telemetry with the run's trace id.
8. *(Stretch)* **Jump to step**: load the steps, pick *Understand query*, choose different
   categories and click **Rewind and resume**. A new answer is produced, and **Versions** lists both.

## 6. Auto-approve

1. Ask `what was decided about Project Atlas in Q1`, turn **Auto-approve steps** on and click
   **Generate summary**.
2. The timeline fills in step by step (the panel polls the run) without stopping. All steps stay
   expandable afterwards.
3. Ask an out-of-scope question (`what's a good pasta recipe?`). The guardrail refuses it with a
   reason.

## 7. Sessions: history, public sharing, popular searches

1. As **User A**, click **New session**, choose **Public**, title it *Voltix renewal review*,
   and click **Create session**. Run a search and a summary in it.
2. In the sidebar, **My history** lists both sessions with 🔒/🌐 badges. Click the earlier one:
   its queries and answers load. Click **Search again** on a query to rerun it with its filters.
   The owner can rename or archive it. The **Public session** toggle changes its visibility.
3. **Popular searches** lists frequent queries from public sessions. Clicking one prefills the
   box and searches.
4. *(Stretch)* **Add file to this session**: upload a small `.md` or `.pdf` (≤ 10 MB). A 📎 chip
   appears. Turn on **Session files only** and search: only the uploaded file matches.

## 8. Public session viewed by the restricted user

1. As **User B**, open **Public sessions** in the sidebar and click *Voltix renewal review*.
2. User B sees the session's queries, but result counts only include documents **they** can
   access, and the answer shows *"hidden because it used documents you can't access"*. Public
   visibility never weakens the ACL.
3. User B clicks **Search again**. The search runs in **User B's own** session with User B's
   permissions.

## 9. Errors and logout

1. Stop Postgres (`docker compose stop postgres`) and run a search. You see *"Search failed…
   (trace id: …)"* and no stack trace. Restart Postgres.
2. Click **Log out**. You're back on the login page, and the token has been revoked.
