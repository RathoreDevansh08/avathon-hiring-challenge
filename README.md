# avathon-hiring-challenge

**Enterprise Knowledge Assistant**: search, a knowledge graph and an agentic RAG workflow over a
company's unstructured documents. This is a submission for problem **S2: Gen AI for Enterprise
Documents**. The problem statement and the original requirements are kept unchanged in
[Challenge statement (S2)](#challenge-statement-s2). The short technical write-up (approach,
rejected alternatives, results and limitations) is in [WRITEUP.md](WRITEUP.md).

▶️ **Demo video:** [watch the walkthrough and Streamlit demo](https://drive.google.com/file/d/1QMW7bMtO1TiSxxLf1vMflrLT_JmwtZHt/view?usp=sharing)

## Table of contents

1. [Project description](#1-project-description)
2. [How to run (with package requirements)](#2-how-to-run-with-package-requirements)
3. [Data model](#3-data-model)
4. [Agentic orchestration](#4-agentic-orchestration)
5. [Knowledge graph](#5-knowledge-graph)
6. [Sample search and summarisation flow, end to end](#6-sample-search-and-summarisation-flow-end-to-end)
7. [Future scope](#7-future-scope)
8. [Challenge statement (S2)](#challenge-statement-s2)
9. [Further reading](#further-reading)

---

## 1. Project description

Internal users at a company drowning in emails, Teams threads, meeting notes, contracts, SOPs,
reports, design docs, GitHub repos, SharePoint and Confluence pages need two things:

1. **Find documents.** Get a ranked, filtered list of the documents they are allowed to see, for
   a semantic or full-text query.
2. **Get answers.** Get a summarised answer with `[n]` citations, produced by a state-managed
   agentic workflow that they can inspect, approve, edit and rewind at each step.

**Who it is for:** employees of the fictional company **Avathon** (12 seeded users across
4 teams: Grid Ops, Platform Eng, Legal & Procurement, Field Service). Each user only sees the
documents behind their access items (email groups, Teams channels, meeting series, repos,
SharePoint folders, Confluence spaces).

### Key features

- **Hybrid search over a knowledge graph.** PostgreSQL full-text search (`tsvector`), pgvector
  semantic search (HNSW) and a graph-anchored ranking from Neo4j are fused with Reciprocal Rank
  Fusion (k = 60). Optional graph expansion and cross-encoder reranking follow. Every metadata
  filter (people *by role*, dates *by kind*, type, container, team, topic, entity, status
  attributes, "related to doc X"…) compiles into the same SQL statement as the ranking.
- **Agentic RAG with human review and rewind.** A LangGraph workflow runs a scope guardrail,
  turns the question into structured filters, picks hyperparameters per document category, runs
  category specialist agents in parallel, merges and reranks their evidence, writes a cited answer
  and checks its faithfulness. The user reviews the plan, the sources and the answer
  (approve / edit / reject and regenerate), or turns on auto-approve. Runs are checkpointed in
  Postgres and can be rewound to an earlier step and resumed on a new branch.
- **Username/password login with document-level access control.** argon2id password hashes,
  lockout after 5 failures, hashed session tokens. The ACL is enforced inside every SQL and Cypher
  query (`access_item_ids && :ctx_items`), never by filtering results afterwards.
- **Public and private sessions, history and popular searches.** Sessions record every search
  and answer. Public sessions never weaken the ACL: a viewer only sees result ids and answers
  built from documents they can access themselves.
- **Telemetry.** One `trace_id` per user action links the trace, the retrieval events (with
  per-stage latency), every agent step (with hyperparameters and review action) and every LLM
  call (tokens, latency). A buffered writer keeps telemetry off the request path. Analytics views
  summarise usage, latency, review actions and error rates.
- **Evaluation.** A golden-query runner computes Precision@k, Recall@k, MRR, nDCG@10,
  faithfulness (LLM judge, claim by claim), key-fact recall, citation precision, filter-extraction
  F1, refusal accuracy and ACL violations, then writes a Markdown + CSV report.
- **Synthetic "Avathon" corpus of about 200 documents** (203 files with sidecar metadata) across
  all 3 categories and 12 document types, with planted facts, planted links and extraction
  ground truth, so the metrics have known correct answers.

### Module map

The codebase is split into modules with one-way dependencies (enforced by `import-linter`). This
table is taken from [CAPABILITY-MAP.md](CAPABILITY-MAP.md):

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

**Build order:** `platform` → `telemetry`, `sample-data`, `identity` → `ingestion` → `retrieval`
→ `agent-workflow` → `sessions`, `evaluation` → `ui`. The UI also calls `retrieval` directly for
search without a summary.

```mermaid
flowchart TB
    ui[ui<br/>Streamlit]
    sessions[sessions]
    evaluation[evaluation]
    agent[agent-workflow<br/>LangGraph]
    retrieval[retrieval]
    ingestion[ingestion]
    telemetry[telemetry]
    sample[sample-data]
    identity[identity]
    platform[platform]
    ui --> sessions & agent & retrieval & identity
    sessions --> agent & identity
    evaluation --> agent & retrieval & telemetry
    agent --> retrieval & telemetry
    retrieval --> ingestion & identity & telemetry
    ingestion --> sample & telemetry & platform
    telemetry --> platform
    sample --> platform
    identity --> platform
```

---

## 2. How to run (with package requirements)

All commands below come from the module CLIs (`src/knowledge_assistant/*/__main__.py`) and
[spec/SPEC.md](spec/SPEC.md). They are written for a POSIX shell (Git Bash works on Windows).

### Prerequisites

| Tool | Why | Notes |
|---|---|---|
| **Docker Desktop** (Compose v2) | Runs PostgreSQL 16 + pgvector, Neo4j 5 Community and, optionally, Ollama | Give the Docker VM about 8 GB of memory if you also run Ollama |
| **Python 3.12** | `requires-python = ">=3.12,<3.13"` | `uv` can install it for you (`uv python install 3.12`) |
| **[uv](https://docs.astral.sh/uv/)** | Package and environment manager; `uv.lock` is committed | Also needed by the git hooks |
| **LLM access** (one of) | Query understanding, extraction, synthesis, verification, judge | See below |

**LLM options.** The provider is a configuration choice (`LLM_PROVIDER`), never a code change:

- **Hosted, recommended:** `openai_compatible` with a **Groq API key** (create one at
  <https://console.groq.com/keys>). Groq has a free tier with rate limits, which is enough for the
  demo and the synthetic corpus. Any other OpenAI-compatible endpoint (OpenRouter, Cerebras,
  Together, a self-hosted vLLM/TGI server) works by changing `LLM_BASE_URL` and the model names.
  Hosted inference sends prompts, including document text, to the provider. That is fine for the
  synthetic corpus but real company data needs a DPA or a self-hosted endpoint.
- **Local, offline:** `ollama` with the compose `ollama` service (`qwen2.5:7b-instruct` as the
  `smart` tier, `llama3.2:3b` as the `fast` tier). It needs no key but is slow on CPU (44–66 s
  per structured reply was measured during platform work). An NVIDIA GPU can be passed through
  with `docker-compose.gpu.yml`.

Embeddings (`BAAI/bge-small-en-v1.5`, 384 dimensions) and the reranker
(`cross-encoder/ms-marco-MiniLM-L-6-v2`) always run locally on CPU through
`sentence-transformers`. Their weights download on first use.

### Main dependencies (from `pyproject.toml`)

| Area | Packages |
|---|---|
| Agent orchestration | `langgraph`, `langgraph-checkpoint-postgres`, `langchain-core` |
| LLM providers | `openai`, `langchain-openai`, `langchain-ollama` (imported only in `platform.llm.providers`) |
| Local models | `sentence-transformers`, `torch` (CPU-only wheel index) |
| Databases | `sqlalchemy`, `psycopg[binary]`, `psycopg-pool`, `pgvector`, `alembic`, `neo4j` |
| Models and settings | `pydantic`, `pydantic-settings`, `pyyaml` |
| Auth | `argon2-cffi` |
| Parsing and rendering | `pypdf`, `python-docx`, `selectolax`, `reportlab` |
| UI and logging | `streamlit`, `structlog`, `httpx2` |
| Dev (`uv sync` installs them) | `pytest`, `pytest-cov`, `ruff`, `mypy`, `import-linter`, `pre-commit`, `detect-secrets`, `types-pyyaml` |

### Step by step

**1. Configure the environment.**

```bash
cp .env.example .env
```

Then edit `.env`:

- `LLM_API_KEY=`: paste your Groq key here (or set `LLM_PROVIDER=ollama` to stay offline).
  **Never commit `.env`**. It is git-ignored and `detect-secrets` runs in the pre-commit hooks.
- `NEO4J_PASSWORD`: change the placeholder to a local password of your choice.
- The other defaults work as they are: `DATABASE_URL` points at `localhost:5433`, the embedder and
  reranker settings, `LOG_LEVEL`, and `TELEMETRY_STORE_PROMPTS=false` (only prompt hashes are
  stored). `LANGSMITH_API_KEY` is optional.
- On a rate-limited free tier, lower `LLM_MAX_CONCURRENCY` (default 4, parallel LLM calls during
  ingestion) and raise `LLM_MAX_ATTEMPTS` (default 3, retries with backoff on HTTP 429).

**2. Start the backing services.**

```bash
docker compose up -d postgres neo4j         # add `ollama` only if LLM_PROVIDER=ollama
```

> **Postgres is published on host port 5433**, not 5432, so it doesn't clash with a native
> PostgreSQL. Neo4j uses 7474 (browser) and 7687 (bolt). Ollama uses 11434.

For the local LLM, also pull the models once (idempotent):

```bash
docker compose up -d ollama
uv run python -m knowledge_assistant.platform pull-models
# optional NVIDIA GPU:
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d ollama
```

**3. Install dependencies and apply migrations.**

```bash
uv sync                                     # creates .venv with app + dev dependencies
uv run pre-commit install                   # git hooks (contributors only)
uv run alembic upgrade head                 # schemas: identity, docs, telemetry, sessions, eval, agent
```

**4. Check the stack.**

```bash
uv run python -m knowledge_assistant.platform check            # PG, pgvector, schemas, Neo4j, embedder, LLM ping
uv run python -m knowledge_assistant.platform check --no-llm   # skip the LLM ping
```

It prints one line per component and exits non-zero if anything fails.

**5. Seed users and validate the corpus.**

The seed command reads the demo password from the `SEED_USER_PASSWORD` environment variable (at
least 12 characters). It is hashed with argon2id and never stored or logged in plain text. Pick
your own value. No password is written in this repository.

```bash
export SEED_USER_PASSWORD='<your-demo-password>'
uv run python -m knowledge_assistant.identity seed --from data/seed     # teams, users, access items, grants
uv run python -m knowledge_assistant.identity list-users               # check the directory
uv run python -m knowledge_assistant.sample_data validate --root data   # contract, ids, planted facts, counts
```

**6. Ingest the corpus** (vector + full-text + knowledge graph):

```bash
uv run python -m knowledge_assistant.ingestion run --source data/raw   # add --force to re-process, --prune to drop deleted files
uv run python -m knowledge_assistant.ingestion graph-sync --verify     # compare the Neo4j projection with Postgres (exit 1 on drift)
uv run python -m knowledge_assistant.ingestion graph-schema            # (re)create Neo4j constraints and indexes on their own
```

The run prints an `IngestionReport` as JSON: counts per sub_type, field coverage, provisional
entities, dropped extractions and link counts per type. Extraction results are cached by
`content_hash`, so a second run over unchanged files makes no LLM calls.

**7. Launch the UI.**

```bash
uv run streamlit run src/knowledge_assistant/ui/app.py                 # http://localhost:8501
```

Or run the whole stack in Docker. The `app` container applies migrations on start and serves
Streamlit on port 8501. You still seed and ingest from the host as above:

```bash
docker compose up --build
docker compose down          # stop (data kept)
docker compose down -v       # stop and wipe all volumes
```

**8. Run the evaluation.**

```bash
uv run python -m knowledge_assistant.evaluation run --suite eval/golden_queries.yaml --suite eval/out_of_scope.yaml --k 5 --k 10
uv run python -m knowledge_assistant.evaluation run --only 'GQ-REL-*' --no-judge     # quick subset, no LLM judge
uv run python -m knowledge_assistant.evaluation report --run latest --out reports/   # Markdown + CSV
```

Other `run` options: `--variants hybrid hybrid+graph`, `--concurrency 4`,
`--judge-provider/--judge-model` (or `EVAL_JUDGE_PROVIDER` / `EVAL_JUDGE_MODEL`) to let a different
model judge, and `--report-out DIR` to write the report straight away. Without `--suite`, both
default suite files are used when they exist.

**9. Tests and quality gate.**

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy src
uv run lint-imports                                        # capability-map dependency contracts
uv run pytest -m "not integration and not eval" --cov=knowledge_assistant --cov-report=term-missing
uv run pytest -m integration                               # needs the compose services
uv run pytest -m eval                                      # live LLM; slow; on demand only
```

| pytest marker | Meaning |
|---|---|
| *(none)* | Unit tests: no services; fake LLM, embedder and reranker |
| `integration` | Needs the Docker Compose Postgres and Neo4j |
| `eval` | Live-LLM evaluation suite; slow, run on demand only |
| `requires_ollama` | Needs the local `ollama` service with models pulled |
| `requires_llm_api` | Needs a hosted LLM API key (`LLM_API_KEY`) and network access |

Coverage must stay at or above 80% (`fail_under = 80`; the UI and `__main__` files are excluded).

### Demo users

The 12 seeded users are listed in [`data/seed/users.yaml`](data/seed/users.yaml) and their
access in [`data/seed/user_access.yaml`](data/seed/user_access.yaml). All of them log in with the
password you put in `SEED_USER_PASSWORD`. Useful pairs for the demo:

| Username | Team | Why use them |
|---|---|---|
| `priya.nair` | Legal & Procurement | Full legal access: contracts, the Voltix renewal meetings |
| `rahul.mehta` | Grid Ops | Grid Ops plus the Voltix renewal series and the legal contracts folder |
| `tomas.lindqvist` | Platform Eng | Repos, design docs, Confluence |
| `marco.silva` | contractor (restricted) | Only `#field-service`, `#general`, the FieldOps repo and the FIELD Confluence space. Shows the ACL difference |

[docs/demo-script.md](docs/demo-script.md) is a 15-minute walkthrough of every feature.

### Sample questions

Each question below returns its expected documents in the top 5 results, run as the listed user
on the sample corpus. Search first, then click **Generate summary** for a cited answer.

| Log in as | Query | What it shows |
|---|---|---|
| `rahul.mehta` | Which meetings did Rahul attend about the Voltix renewal? | Graph: person → attended → meeting about Voltix (COL-MTG-001/002/003) |
| `tomas.lindqvist` | What was decided in the Atlas steering committee meetings? | Decisions taken from the meeting series (COL-MTG-004…007) |
| `tomas.lindqvist` | Which documents implement the Renewal Reminder Service Design v2? | Document-to-document links (design → PR/README) |
| `lena.vogel` | Who worked on Project Beacon? | People connected to a project in the graph |
| `rahul.mehta` | List the active SOPs for grid operations. | Filters by type and status |
| `rahul.mehta` | What is the latest maintenance plan for Lakeside Substation? | Latest version wins; superseded versions are ranked lower |
| `mei.chen` | When is Project Atlas scheduled to go live? | Answer drawn from several sources |
| `kiran.rao` | Did GridSight meet the Brightwater availability guarantee in February 2026? | Reports + Teams + meetings |
| `lena.vogel` | How quickly does Kestrel deliver critical spare parts to North Ridge? | Contract + SOP + SharePoint |
| `priya.nair` | What is the notice period for the Voltix maintenance agreement? | Good one for summarisation (expected: 90 days, written notice) |

To see access control, ask the last question as `priya.nair` and then as the restricted
`marco.silva`: Marco never sees the contract. Questions outside professional use, such as
*"Should I put my savings into index funds?"*, are refused by the guardrail.

---

## 3. Data model

The full contract is [spec/DATA-MODEL.md](spec/DATA-MODEL.md). Four principles drive it:

1. **Three kinds of metadata, never mixed up**, each with `source` provenance:
   - `system`: from the source system (sender, attendees, dates, PR state). Trusted and used for
     hard filters.
   - `extracted`: an LLM read the content. Carries a `confidence` and an evidence span. Items
     whose span doesn't contain the claimed value are dropped.
   - `derived`: computed (similarity links, series order, the latest-version flag).
2. **Canonical ids for everything that can be named.** "Priya", "P. Nair" and
   `priya.nair@avathon.example` all resolve to `person:priya.nair`. "Voltix", "Voltix Ltd" and
   "VLX" all resolve to `org:voltix`.
3. **Postgres is the source of truth; Neo4j is a projection** that can always be rebuilt from it.
4. **Every searchable field** has a Postgres column with an index, a graph node or edge, and a
   field in `SearchFilters` that the agent can fill from natural language.

### Categories and document types

3 categories, 12 `sub_type`s. `category` is derived from `sub_type`. `event_at` is the one date
that answers "when did this happen" for each type.

| Category | sub_type | Source system | `event_at` means | People roles |
|---|---|---|---|---|
| **a. collaboration** | `email_thread` | outlook | last message sent | sender, recipient, cc, mentioned |
| | `teams_thread` | teams | last message posted | participant, mentioned |
| | `meeting` | teams_meetings | meeting start | organizer, attendee, absentee, presenter, mentioned |
| **b. enterprise** | `contract` | sharepoint | effective date | owner, signatory, approver |
| | `sop` | sharepoint / confluence | effective date | owner, author, approver |
| | `report` | sharepoint | period end | author, reviewer |
| | `design_doc` | confluence / sharepoint | last status change | author, reviewer, approver |
| **c. knowledge** | `github_readme` | github | last commit | author, contributor |
| | `github_issue` | github | opened (or closed) | author, assignee, mentioned |
| | `github_pr` | github | merged / closed / opened | author, reviewer, assignee, mentioned |
| | `sharepoint_doc` | sharepoint | last modified | author, last_editor |
| | `confluence_page` | confluence | last modified | author, contributor, last_editor |

Each type also has typed attributes, for example contracts carry `contract_type`, `counterparty`,
`value_amount`, `expiry_date`, `renewal_notice_days`, `auto_renew` and `status`. PRs carry `repo`,
`state`, `labels`, `files_changed` and `closes_issues`.

### Source metadata contract (sidecar `.meta.json`)

Every corpus file `X` has a sidecar `X.meta.json`. This is what a real connector would deliver,
and ingestion accepts nothing else. It is a Pydantic **discriminated union on `sub_type`**
(`knowledge_assistant.sample_data.contracts.SourceMeta`): common fields plus a typed `attributes`
object.

Common fields: `doc_id` (for example `COL-MTG-001`), `sub_type`, `title`, `source_system`,
`source_url`, `format` (pdf/docx/md/json/html/txt), `container {kind, id}`, `access_item_ids`
(the ACL, at least one), `owning_team`, `people [{person, role, attrs?}]`, `created_at`,
`updated_at`, `event_at`, `thread_id` / `series_id`, `parent_id`, `version` / `supersedes`,
`attachments`, `references`, `language` and `sensitivity` (public/internal/confidential/restricted).

A real example from the corpus (`COL-MTG-001.meta.json`, shortened):

```json
{"doc_id": "COL-MTG-001", "sub_type": "meeting", "title": "Voltix renewal sync #1",
 "source_system": "teams_meetings", "format": "md",
 "container": {"kind": "meeting_series", "id": "mtg-voltix-renewal"},
 "access_item_ids": ["mtg-voltix-renewal"], "owning_team": "legal-procurement",
 "people": [{"person": "priya.nair", "role": "organizer"},
            {"person": "rahul.mehta", "role": "attendee", "attrs": {"required": true, "attended": true}},
            {"person": "ext:j.okafor@voltix.example", "role": "attendee", "attrs": {"attended": true}},
            {"person": "david.okoye", "role": "absentee", "attrs": {"attended": false}}],
 "event_at": "2026-09-08T09:00:00+00:00", "series_id": "series-voltix-renewal",
 "attachments": ["ENT-CON-001"], "sensitivity": "confidential",
 "attributes": {"occurrence_no": 1, "duration_min": 45, "location": "Teams",
                "agenda": ["Current agreement terms", "Service performance", "Next steps"]}}
```

### Extracted metadata

One structured LLM call per document (fast tier, temperature 0), cached by `content_hash`:

| Field | Types |
|---|---|
| `topics` (up to 8, mapped to the controlled vocabulary in `ingestion/vocabulary.yaml`) | all |
| `entities_mentioned` (project / org / system / component / product / location) | all |
| `people_mentioned`, `doc_mentions` ("the Voltix contract", `#123`, doc ids) | all |
| `key_dates` (deadline / renewal / go_live / incident / review) | all |
| `summary_1line` | all |
| `decisions`, `action_items` (owner, due, status) | collaboration types + design docs |

Every item needs an evidence span (character offsets in the text).

### Canonical ids and resolution

| Kind | Id format | Registry |
|---|---|---|
| Internal person | `person:<username>` (e.g. `person:rahul.mehta`) | seeded users + aliases |
| External person | `ext:<email>` (e.g. `ext:j.okafor@voltix.example`) | `data/seed/external_contacts.yaml` |
| Organization / project / system / component / product / location | `org:` / `proj:` / `sys:` / `comp:` / `prod:` / `loc:` (e.g. `org:voltix`, `proj:atlas`, `loc:north-ridge`) | `data/seed/entities.yaml` |
| Topic | vocabulary id | `ingestion/vocabulary.yaml` |
| Container / access item | e.g. `chan-grid-ops`, `mtg-voltix-renewal`, `sp-legal-contracts` | `data/seed/access_items.yaml` |

Names resolve in a fixed order: (1) exact id, email or username → (2) exact alias,
case-insensitive → (3) Neo4j full-text index on names and aliases, within the same type →
(4) embedding similarity ≥ 0.85, within the same type → (5) otherwise a `provisional` entity
that is listed in the ingestion report. People and topics are never invented; unresolved names
are reported instead.

### Postgres schemas

Each module owns one schema and no other module writes to it.

| Schema (owner) | Tables |
|---|---|
| `docs` (ingestion) | `documents` (one row per doc: type, dates, container, team, sensitivity, `is_latest`, `attributes jsonb`, **`access_item_ids text[]`**, denormalized `person_ids` / `topic_ids` / `entity_ids`), `chunks` (text, `section_path`, char offsets, `speakers[]`, `embedding vector(384)`, generated `tsv tsvector`), `people`, `entities`, `topics`, `doc_people` (role + attrs), `doc_entities`, `doc_topics`, `doc_dates` (kind + date), `doc_links`, `doc_mentions`, `action_items`, `decisions`, `extraction_cache` |
| `identity` | `teams`, `users` (argon2id hash, lockout counters), `access_items`, `user_access_items`, `auth_sessions` (SHA-256 of the token only), `login_events` |
| `sessions` | `search_sessions` (owner, title, private/public), `session_queries` (query, mode, filters, result ids, agent thread id, answer, cited ids), `session_files`, materialized view `mv_popular_searches`, `mv_refresh_log` |
| `telemetry` | `traces`, `llm_calls`, `retrieval_events`, `agent_steps`, `feedback`; views `v_llm_usage_daily`, `v_retrieval_latency`, `v_agent_review_actions`, `v_error_rate` |
| `eval` | `runs` (git sha, config, judge prompt version, corpus hash), `query_results`, `metric_summary` |
| `agent` | LangGraph `PostgresSaver` checkpoint tables (`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `checkpoint_migrations`) |

Indexes: GIN on the ACL and the denormalized id arrays, GIN `jsonb_path_ops` on `attributes`,
btree on `(category, event_at)`, `(sub_type, event_at)`, container, team, `doc_dates(kind, at)` and
`doc_people(person_id, role)`, **HNSW** on `chunks.embedding` and **GIN** on `chunks.tsv` and
`chunks.speakers`. Because filters live in arrays on the `documents` row, a filter such as
"person X + topic Y + last month" runs in the **same SQL statement** as the FTS or vector ranking,
in one round trip. Vector queries use `hnsw.iterative_scan = relaxed_order`, so a selective filter
doesn't starve HNSW recall.

### Access-control model

- `identity.access_items` holds every email group, Teams channel, meeting series, GitHub repo,
  SharePoint folder and Confluence space. `identity.user_access_items` maps users to them. This is
  the "common portal" mapping from the problem statement.
- At login, the user's grants become an immutable `AccessContext {user_id, username, person_id,
  display_name, team_ids, access_item_ids}` that is passed explicitly to every call.
- **Rule:** a document is visible if and only if `doc.access_item_ids ∩ ctx.access_item_ids ≠ ∅`,
  or it is a session upload owned by the user (`owner_user_id` + `session_id`).
- The same rule runs inside SQL (the first clause of every compiled filter) and inside Cypher (on
  every node of every path), so no code path sees a row before the ACL is applied.

```mermaid
erDiagram
    USERS }o--|| TEAMS : "member of"
    USERS ||--o{ USER_ACCESS_ITEMS : granted
    ACCESS_ITEMS ||--o{ USER_ACCESS_ITEMS : grants
    USERS ||--o{ AUTH_SESSIONS : "logs in"
    ACCESS_ITEMS ||--o{ DOCUMENTS : "listed in access_item_ids"
    DOCUMENTS ||--|{ CHUNKS : "split into"
    DOCUMENTS ||--o{ DOC_PEOPLE : has
    PEOPLE ||--o{ DOC_PEOPLE : "plays role"
    DOCUMENTS ||--o{ DOC_ENTITIES : about
    ENTITIES ||--o{ DOC_ENTITIES : "appears in"
    DOCUMENTS ||--o{ DOC_TOPICS : tagged
    TOPICS ||--o{ DOC_TOPICS : tags
    DOCUMENTS ||--o{ DOC_DATES : dated
    DOCUMENTS ||--o{ DOC_LINKS : "links to"
    DOCUMENTS ||--o{ ACTION_ITEMS : yields
    DOCUMENTS ||--o{ DECISIONS : records
    USERS ||--o{ SEARCH_SESSIONS : owns
    SEARCH_SESSIONS ||--|{ SESSION_QUERIES : contains
    SESSION_QUERIES |o--o| AGENT_CHECKPOINTS : "agent_thread_id"
    SESSION_QUERIES }o--o{ DOCUMENTS : "result and cited ids"
    TRACES ||--o{ LLM_CALLS : records
    TRACES ||--o{ RETRIEVAL_EVENTS : records
    TRACES ||--o{ AGENT_STEPS : records
    EVAL_RUNS ||--o{ QUERY_RESULTS : contains
    QUERY_RESULTS }o--|| TRACES : "trace_id"
```

---

## 4. Agentic orchestration

The workflow is a LangGraph `StateGraph` over a Pydantic `AgentState`
(`src/knowledge_assistant/agent_workflow/graph.py`). Three review nodes stop for a human in manual
mode.

```mermaid
flowchart TD
    START([START]) --> guardrail
    guardrail -- "out_of_scope / unsafe" --> refuse --> END1([END])
    guardrail -- in_scope --> understand[understand_query]
    understand --> rp{{"review_plan ⏸ HITL 1"}}
    rp -- "approve / edit" --> configs[select_configs]
    rp -- "reject + instruction" --> understand
    configs -- "Send()" --> collab[collaboration_agent]
    configs -- "Send()" --> ent[enterprise_agent]
    configs -- "Send()" --> know[knowledge_agent]
    collab --> merge[merge_rerank]
    ent --> merge
    know --> merge
    merge --> rs{{"review_sources ⏸ HITL 2"}}
    rs -- "approve / edit pins and drops" --> synth[synthesize]
    rs -- "reject" --> configs
    synth --> verify
    verify -- "faithfulness below 0.8, at most 1 revision" --> synth
    verify --> ra{{"review_answer ⏸ HITL 3"}}
    ra -- "approve / edit answer" --> END2([END])
    ra -- "reject: regenerate with instruction" --> synth
```

### Nodes

| Node | Model tier | What it does |
|---|---|---|
| `guardrail` | fast, temperature 0 | A rule pre-filter refuses obvious prompt-injection markers and requests for colleagues' personal data with no LLM call. Everything else is classified `in_scope` / `out_of_scope` / `unsafe`. LLM errors fail the run, so the guardrail can't fail open |
| `refuse` | — | Ends the run with a polite reason |
| `understand_query` | smart, temperature 0 | Rewrites the query and turns it into a structured `SearchFilters`: people **with roles** ("Rahul attended" → attendee), dates **with kinds** ("expiring before June" → expiry), sub_types, containers, entities, topics, attribute predicates, `latest_only` and `related`. Names go through `retrieval.resolve_mentions`, so filters only hold canonical ids. It classifies the question shape (`lookup` / `relational` / `mixed`) and picks 1–3 categories. It never widens filters the user set. The extracted filters are only guesses, so a cheap retrieval probe (no LLM call) checks them: if they match no chunk the user can see while the user's own filters do, the guesses are dropped and the plan says so. This stops a wrong category or sub_type from hiding the documents search already found |
| `review_plan` ⏸ | — | HITL 1: shows the rewritten query, question shape, categories and filters as editable chips |
| `select_configs` | fast, temperature 0 | The config agent proposes hyperparameters per category. Code clamps them to hard bounds (below) and logs any clamping |
| category agents | per config | Run in parallel through `Send()`. Each calls `retrieve_chunks(mode="hybrid", filters ∧ category)`. For relational or mixed questions it may also call up to 3 allow-listed graph tools (graph templates, action items, decisions); the docs they find join the context through a second ACL-filtered retrieval. The LLM then extracts `Finding`s from the numbered evidence only |
| `merge_rerank` | cross-encoder | Unions and dedupes chunks, reranks them against the rewritten query, drops chunks under the category's threshold, applies pins and exclusions, keeps the top 12 |
| `review_sources` ⏸ | — | HITL 2: candidate chunks with rerank scores and previews, plus the findings. The user can pin or drop documents |
| `synthesize` | smart, temperature = lowest of the used categories | Answers only from the merged chunks with `[n]` markers mapped to `Citation{n, doc_id, chunk_id, title, quote}`. Says "Not found in accessible documents." when the context is not enough |
| `verify` | fast | Splits the answer into claims and checks each against its cited chunks. Faithfulness below 0.8 triggers one revision listing the unsupported claims. If it still fails, the UI flags the answer |
| `review_answer` ⏸ | — | HITL 3: the answer, citations, faithfulness and unsupported claims |

### Category hyperparameter bounds

Code: `agent_workflow/configs.py`. These are the bounds the code clamps to.

| Category | temperature | k | rerank threshold | graph_expand | Answer style |
|---|---|---|---|---|---|
| collaboration | 0.2–0.5 (default 0.4) | 8–16 (12) | 0.0–0.1 (0.0) | on | gist; who said what, when |
| enterprise | **0.0, fixed** | 4–8 (6) | 0.3–1.0 (0.3) | off | precise; quote clauses verbatim; cite every sentence |
| knowledge | 0.0–0.3 (0.2) | 6–12 (8) | 0.1–0.2 (0.15) | on | technical; include paths, links and snippets |

This is requirement 7 of the problem statement: team channels get looser, broader retrieval;
contracts, SOPs and reports get deterministic, precise answers.

### Human in the loop

Each review node calls LangGraph `interrupt()` with a `PendingReview {point, payload,
editable_fields}`. The UI resumes it with a `ReviewCommand {action, patch, instruction}`:

| Action | Plan (HITL 1) | Sources (HITL 2) | Answer (HITL 3) |
|---|---|---|---|
| **approve** | continue to `select_configs` | continue to `synthesize` | finish the run |
| **edit** | patch `rewritten_query`, `question_shape`, `categories`, `filters`, then continue | patch `pinned_doc_ids`, `excluded_doc_ids` (merged chunks are recomputed), then continue | patch `draft_answer` (citations are rebuilt), then finish |
| **reject** | back to `understand_query` with the instruction | back to `select_configs` | regenerate: back to `synthesize` with the instruction |

Patches are validated against a per-point schema (`extra="forbid"`). The `user` / ACL fields and
run-control fields can never be edited.

**Auto vs manual mode.** In `manual` mode the run stops at each review point. In `auto` mode
(the UI's auto-approve toggle) the review nodes approve straight through. Every step is still
recorded and can be inspected afterwards.

### State, checkpoints and rewind

- **Checkpointer:** `PostgresSaver` (`langgraph-checkpoint-postgres`) on a psycopg pool pinned to
  the `agent` schema. The thread id is the session query id, so a run survives an app restart and
  resumes from its last checkpoint. Deserialization is limited to an allowlist of the project's
  own state types.
- **Rewind:** `list_steps(thread_id, ctx)` returns the step checkpoints.
  `rewind(thread_id, checkpoint_id, ctx, patch=...)` applies `update_state` on that checkpoint as
  the node that produced it and resumes, which forks a new branch. The original history is kept
  and the UI lists both as versions. Only plan and source fields can be patched. `refuse` and
  `verify` can't be rewound to, because their successors are chosen at runtime.
- **Ownership:** `start_run`, `resume`, `get_run`, `list_steps` and `rewind` all check that
  `ctx.user_id` owns the thread. Unknown and foreign threads both raise `ThreadNotFound`, so a
  thread's existence never leaks.
- **Bounded work:** every invocation uses `recursion_limit = 25` graph steps, at most 1
  verification revision and at most 3 graph calls per category agent. The LLM never writes SQL or
  Cypher.
- **Traceability:** every step node appends a `StepRecord` to the state and writes an
  `agent_steps` telemetry row (hyperparameters, input and output summaries, latency). Review nodes
  attach the review action (`approved` / `edited` / `rejected` / `rewound`) to the step they
  reviewed.

---

## 5. Knowledge graph

### Why a graph

Vector search answers "which passages *sound like* my question". Many enterprise questions are
about **relationships** instead:

- *"Which meetings did Rahul attend about the Voltix renewal?"* (person + role + organization)
- *"Which documents implement the Renewal Reminder Service Design v2?"* (doc → doc link type)
- *"Show me everything related to the Voltix maintenance agreement"* (multi-hop neighbourhood)
- *"Who worked on Project Beacon?"*, *"What was decided in the Atlas steering meetings?"*

The wording in the relevant documents often doesn't match the question. A Teams thread that
debates "the notice clause" never says "Voltix Inverter Maintenance Agreement 2025". The graph
connects them anyway, through explicit links (attachments, references, PR closes issue), resolved
mentions and shared entities. It also gives **provenance**: every graph-found result carries the
path that explains it, for example
`Voltix ← PARTY ← ENT-CON-001 ← DISCUSSES ← COL-TMS-001`.

### How ingestion builds it

```
discover (file + .meta.json, validated against SourceMeta)
  → parse → chunk (message-aware, ~400 tokens, 60 overlap) → embed (bge-small, 384-d)
  → extract (LLM, per-type schema, evidence spans; cached by content_hash)
  → resolve (people, entities, topics → canonical ids)
  → write Postgres (one transaction per doc)
  → project to Neo4j (MERGE in UNWIND batches of 1000; per-doc replace of outgoing edges)
  → corpus link pass (diff) → derived facts (WORKS_ON, topic degree)
```

**Postgres is the source of truth.** The Neo4j projection is computed from Postgres rows by pure
`build_*` functions (`ingestion/graph_store.py`). `ingestion graph-sync` rebuilds it, and
`graph-sync --verify` compares node and edge counts and edge-list hashes with Postgres and exits 1
on drift.

### Nodes

| Label | Key | Notes |
|---|---|---|
| `Document` + one type label (`Email`, `TeamsThread`, `Meeting`, `Contract`, `SOP`, `Report`, `DesignDoc`, `Readme`, `Issue`, `PullRequest`, `SharePointDoc`, `ConfluencePage`) | `doc_id` | `category`, `sub_type`, `event_at`, `is_latest`, `status`, **`access_item_ids`** (for ACL during traversal), `title` (full-text indexed) |
| `Person` | `person_id` | `display_name`, `aliases` (full-text indexed), `is_external` |
| `Team` | `team_id` | |
| `Entity` + `Organization` / `Project` / `System` / `Component` / `Product` / `Location` | `entity_id` | `name`, `aliases`, `provisional` |
| `Topic` | `topic_id` | `label`, `degree` (used by the supernode guard) |
| `Container` + `Channel` / `Mailbox` / `MeetingSeries` / `Repository` / `Folder` / `Space` | `container_id` | Same id as the access item where one exists |
| `Thread` | `thread_id` | |
| `ActionItem`, `Decision` | `id` | Inherit `access_item_ids` from their document |

### Document-to-document links

The 10 link types of DATA-MODEL §5 (11 enum values, since `REPLY_TO` and `IN_THREAD` share a row):

| Link | Direction | Produced by |
|---|---|---|
| `REFERENCES` | A → B | system `references` + resolved doc mentions (default rule) |
| `ATTACHED` | email/meeting → doc | system `attachments` |
| `REPLY_TO` / `IN_THREAD` | message → thread | system `thread_id` |
| `NEXT_IN_SERIES` | meeting n → n+1 | derived from `series_id` + `occurrence_no` |
| `SUPERSEDES` | new → old | system `supersedes` / version chain |
| `CLOSES` | PR → issue | system `closes_issues` |
| `DISCUSSES` | collaboration → enterprise/knowledge | resolved mention, rule by type pair |
| `IMPLEMENTS` | knowledge → enterprise | resolved mention, rule by type pair |
| `FOLLOWS_UP` | doc → earlier doc | extracted follow-up cue ("as discussed in…") |
| `SIMILAR_TO` | A ↔ B | derived: doc-embedding cosine ≥ 0.85, top 3 per doc |

The link type for a resolved mention comes **from a rule on the (source type, target type)
pair**, with no LLM call: collaboration → enterprise is `DISCUSSES`, knowledge → enterprise is
`IMPLEMENTS`, anything else is `REFERENCES`.

### Other relationships

| Group | Relationships |
|---|---|
| People ↔ documents | `AUTHORED`, `CONTRIBUTED`, `EDITED`, `SENT`, `SENT_TO {kind: to\|cc}`, `ORGANIZED`, `ATTENDED`, `PRESENTED`, `INVITED {attended: false}`, `POSTED_IN`, `REVIEWED`, `APPROVED`, `SIGNED`, `OWNS`, `ASSIGNED`, `MENTIONS_PERSON` |
| People ↔ organization | `MEMBER_OF` (Team), `WORKS_FOR` (external person → Organization), `WORKS_ON` (derived: 2 or more docs about a project with the person in a role) |
| Documents ↔ entities | `ABOUT {role, confidence}`, `PARTY {role: counterparty\|party}` (contract → organization), `MENTIONS_ORG`, `HAS_TOPIC {confidence}` |
| Structure | `IN` (Container), `OWNED_BY` (Team), `IN_THREAD` (Thread), `VISIBLE_VIA` (access container, kept for analytics) |
| Outcomes | `DECIDED` → `Decision`, `HAS_ACTION` → `ActionItem` `-[:ASSIGNED_TO]->` `Person`, outcome `ABOUT` project/system/organization |

Constraints and indexes: uniqueness on every key, range indexes on `Document.event_at`,
`Document.sub_type` and `ActionItem.due`, full-text indexes `docTitles` (titles) and `names`
(people, entity, topic names and aliases).

### Entity and person resolution

Aliases make the graph connect: seed users carry aliases such as `[Rahul, R. Mehta]`, external
contacts such as `ext:j.okafor@voltix.example` carry `[Joy, J. Okafor]`, and entities such as
`org:voltix` carry `[Voltix, VLX]`. Meeting text that says "P. Nair walked through the current
VLX terms" therefore resolves to `person:priya.nair` and `org:voltix`. The corpus deliberately uses
at least 2 aliases for every entity and person to exercise this. At query time,
`retrieval.resolve_mentions` reuses the same registries to turn "Rahul", "Voltix", "#grid-ops" or
a doc id in the question into canonical ids. A document match is checked against the ACL first,
so a mention never confirms that an invisible document exists.

### The 9 graph templates

The LLM never writes Cypher. Retrieval exposes fixed, parameterised templates
(`retrieval/cypher.py`, `retrieval/graph.py`), each with parameter validation, the ACL predicate,
per-hop limits and a 2 s timeout:

| Template | Parameters | Returns |
|---|---|---|
| `related_docs` | doc_id, link_types?, hops (1–3), sub_types? | docs + paths, scored by hop decay × edge weight |
| `docs_by_entity` | entity_ids, roles?, sub_types?, date range? | docs ABOUT / PARTY / MENTIONS the entities |
| `docs_by_person` | person_id, roles?, sub_types?, date range? | docs where the person has those roles |
| `people_for` | entity_id or doc_id | people with roles + weights ("who worked on / who to ask") |
| `decisions` | entity_ids?, date range?, container? | Decision nodes with source docs |
| `action_items` | owner?, status?, due range?, entity_ids? | ActionItem nodes with source docs |
| `thread_or_series` | doc_id | ordered thread / meeting series with prev/next |
| `timeline` | entity_id, date range? | docs ordered by `event_at` |
| `version_chain` | doc_id | SUPERSEDES chain, latest flagged |

### How the graph feeds hybrid search

- **Graph-anchored ranking (third RRF signal).** In hybrid mode, the query's resolved mentions
  drive `docs_by_person`, `docs_by_entity`, a container lookup or `related_docs`. The resulting
  docs form a third ranking that is fused with FTS and semantic by RRF (k = 60). Anchored docs
  still go through SQL with the full compiled filters to pick their best chunk, so the graph can
  *add* candidates but never bypass a filter. If the graph is unavailable, the search continues
  without this signal.
- **Graph expansion (optional, `graph_expand`).** The top 5 seed docs pull in neighbours within
  2 hops over the doc links and shared topic/entity nodes. Score = seed score × 0.5^hops × edge
  weight, with weights REFERENCES/ATTACHED/CLOSES/IMPLEMENTS 1.0, DISCUSSES/FOLLOWS_UP/IN_THREAD/
  NEXT_IN_SERIES 0.9, shared entity 0.8, SIMILAR_TO 0.7, and shared topic 0.6 × IDF
  (`1 / log(1 + degree)`). Collaboration and knowledge agents turn this on by default.
- **Superseded docs** are demoted ×0.5 when the newer version also matches.

### Safety rules on every traversal

- **ACL on every path node:** each `Document`, `ActionItem` and `Decision` on a path must share
  an access item with the user. A path through a document the user can't see is discarded, so its
  existence and its links never leak.
- **Supernode guard:** no expansion through a `Topic`, `Organization` or `Container` with degree
  above 50, so generic hubs don't link everything to everything.
- **Bounded work:** at most 3 hops, per-hop `LIMIT`s and a 2 s timeout per template.

### Example subgraph (real corpus ids)

The Voltix renewal around contract `ENT-CON-001`, drawn from the live Neo4j graph after ingesting
the sample corpus. Every edge shown exists in the database. For readability the picture leaves out
`MENTIONS_*` edges, most `SIMILAR_TO` edges and some attendances.

![Knowledge graph around the Voltix contract ENT-CON-001](docs/images/knowledge-graph.png)

The same neighbourhood as a diagram, from the sidecars and `data/planted_links.yaml`. Solid edges
come from system metadata. The dashed edge is mention-derived (found by extraction).

```mermaid
flowchart LR
    voltix(["org:voltix<br/>Voltix Ltd (Voltix, VLX)"])
    con1["ENT-CON-001<br/>Voltix Inverter Maintenance Agreement 2025<br/>:Contract"]
    con3["ENT-CON-003<br/>Voltix Inverter Maintenance Agreement 2023<br/>:Contract"]
    m1["COL-MTG-001<br/>Voltix renewal sync 1<br/>:Meeting"]
    m2["COL-MTG-002<br/>Voltix renewal sync 2<br/>:Meeting"]
    m3["COL-MTG-003<br/>Voltix renewal sync 3<br/>:Meeting"]
    eml["COL-EML-001<br/>renewal notice email<br/>:Email"]
    tms["COL-TMS-001<br/>Voltix notice clause<br/>:TeamsThread"]
    series[["mtg-voltix-renewal<br/>:MeetingSeries"]]
    rahul(("person:rahul.mehta"))
    priya(("person:priya.nair"))
    joy(("ext:j.okafor@voltix.example"))

    con1 -- "PARTY {counterparty}" --> voltix
    con1 -- SUPERSEDES --> con3
    m1 -- ATTACHED --> con1
    eml -- ATTACHED --> con1
    tms -. "DISCUSSES (mention)" .-> con1
    m1 -- NEXT_IN_SERIES --> m2
    m2 -- NEXT_IN_SERIES --> m3
    m1 & m2 & m3 -- IN --> series
    rahul -- ATTENDED --> m1 & m2 & m3
    rahul -- APPROVED --> con1
    priya -- ORGANIZED --> m1
    priya -- OWNS --> con1
    joy -- SIGNED --> con1
    joy -- WORKS_FOR --> voltix
```

From this one subgraph the system can answer "which meetings did Rahul attend about Voltix",
"what was attached to the first renewal sync", "which Teams thread discusses the contract" and
"what does this contract supersede". Each answer comes with the path that justifies it. Every
document node is checked against the user's access items on its own: the contracts need
`sp-legal-contracts` and the meetings need `mtg-voltix-renewal`, so a user with only one of them
sees only that part of the subgraph.

---

## 6. Sample search and summarisation flow, end to end

**Golden query `GQ-REL-01`** (from `eval/golden_queries.yaml`):

```yaml
- id: GQ-REL-01
  query: Which meetings did Rahul attend about the Voltix renewal?
  as_user: rahul.mehta
  expected_filters:
    people: [{person_id: rahul.mehta, roles: [attendee]}]
    sub_types: [meeting]
    entities: ["org:voltix"]
  relevant_doc_ids: {COL-MTG-001: 2, COL-MTG-002: 2, COL-MTG-003: 2}
  expected_categories: [collaboration]
```

The expected answer: Rahul attended **Voltix renewal sync #1** (`COL-MTG-001`, 2026-09-08),
**#2** (`COL-MTG-002`, 2026-10-06) and **#3** (`COL-MTG-003`, 2026-11-03), all in the
`mtg-voltix-renewal` series organised by Priya Nair. The stages below describe how the code
processes it. No measured numbers are quoted because the evaluation hasn't been run on the full
stack yet.

```mermaid
sequenceDiagram
    autonumber
    actor U as rahul.mehta
    participant UI as Streamlit UI
    participant ID as identity
    participant AG as agent_workflow (LangGraph)
    participant RT as retrieval
    participant PG as Postgres (docs)
    participant NJ as Neo4j
    participant LLM as LLMClient
    participant SS as sessions
    participant TM as telemetry

    U->>UI: username + password
    UI->>ID: authenticate()
    ID-->>UI: session token (only its SHA-256 is stored)
    UI->>ID: resolve_session(token)
    ID-->>UI: AccessContext (person:rahul.mehta, access_item_ids)
    U->>UI: query + Generate summary (manual review)
    UI->>AG: start_run(AgentRequest, ctx, hitl_mode="manual")
    AG->>TM: trace("agent.start_run") opens trace_id
    AG->>LLM: guardrail (fast)
    LLM-->>AG: in_scope
    AG->>RT: resolve_mentions("Rahul", "Voltix")
    RT-->>AG: person:rahul.mehta, org:voltix
    AG->>LLM: understand_query (smart)
    LLM-->>AG: filters, relational, [collaboration]
    AG-->>UI: interrupt: review_plan
    U->>UI: approve (or edit chips)
    UI->>AG: resume(approve)
    AG->>LLM: select_configs (clamped: temp 0.4, k 12, graph_expand on)
    AG->>RT: collaboration_agent: retrieve_chunks(hybrid, filters ∧ collaboration)
    RT->>PG: FTS + vector, ACL + filters in one statement
    RT->>NJ: docs_by_person / docs_by_entity (ACL on every path node)
    RT-->>AG: RRF-fused chunks + graph paths
    AG->>LLM: extract findings from numbered evidence
    AG->>AG: merge_rerank (cross-encoder, top 12)
    AG-->>UI: interrupt: review_sources
    U->>UI: approve (pin or drop docs)
    UI->>AG: resume(approve)
    AG->>LLM: synthesize with [n] citations (smart)
    AG->>LLM: verify claims against cited chunks (fast)
    AG-->>UI: interrupt: review_answer (faithfulness, citations)
    U->>UI: approve
    UI->>AG: resume(approve)
    AG-->>UI: RunStatus completed
    UI->>SS: record_search() and record_answer()
    AG->>TM: agent_steps, llm_calls, retrieval_events (same trace_id)
```

### Stage by stage

**1. Login and `AccessContext`.** `identity.authenticate("rahul.mehta", …)` verifies the
argon2id hash. Wrong password and unknown user give the same generic error with equalised
timing, and 5 failures lock the account for 15 minutes. The browser holds an opaque 32-byte token,
and only its SHA-256 is stored. Every page calls `resolve_session(token)` and gets an immutable
`AccessContext`. For Rahul it holds `person_id = "person:rahul.mehta"` and his access items from
`data/seed/user_access.yaml`, including `mtg-voltix-renewal`, `chan-grid-ops` and
`sp-legal-contracts`.

**2. Guardrail.** The question passes the rule pre-filter (no injection markers, no personal
data request), and the fast-tier classifier marks it `in_scope`.

**3. Mention resolution.** `retrieval.resolve_mentions` finds capitalised spans, then looks
them up in the ingestion registries: "Rahul" is an alias of `person:rahul.mehta` and "Voltix" is
an alias of `org:voltix`. Both are exact alias hits.

**4. Query understanding and plan review.** `understand_query` (smart tier, temperature 0)
produces the structured plan that the golden entry expects:

```
rewritten_query: meetings Rahul attended about the Voltix renewal
question_shape:  relational
categories:      [collaboration]
filters:         people   = [{person_id: person:rahul.mehta, roles: [attendee]}]
                 sub_types = [meeting]
                 entities  = [org:voltix]
```

In manual mode the run stops at **`review_plan`**. The UI shows these filters as chips. Rahul can
approve, edit them (for example, add a date range) or reject with an instruction.

**5. Filter compilation with the ACL clause.** `retrieval.filters.compile_filters` turns the
`SearchFilters` plus the `AccessContext` into SQLAlchemy expressions with bound parameters only.
The ACL is always the first clause:

```
documents.access_item_ids && :ctx_items                                  -- ACL
AND EXISTS (doc_people WHERE person_id = 'person:rahul.mehta' AND role = 'attendee')
AND documents.sub_type IN ('meeting')
AND documents.entity_ids && ARRAY['org:voltix']
AND documents.category = 'collaboration'                                 -- filters ∧ category
```

(Simplified. The real statement is built with SQLAlchemy, never by string concatenation.)

**6. Configs and the category agent.** `select_configs` keeps the collaboration defaults within
bounds: temperature 0.4, k = 12, graph expansion on. The `collaboration_agent` (started by
`Send()`; only one category was selected) calls `retrieve_chunks(mode="hybrid")`:

- **FTS:** `websearch_to_tsquery` on `chunks.tsv`, ranked with `ts_rank_cd`, inside the filtered
  statement.
- **Semantic:** the bge query embedding against the HNSW index on `chunks.embedding`, with the
  same `WHERE` clause and `hnsw.iterative_scan = relaxed_order`.
- **Graph anchor:** `docs_by_person(person:rahul.mehta)` and `docs_by_entity(org:voltix)` in
  Neo4j, with the ACL checked on every path node. The meetings are reached through
  `(person:rahul.mehta)-[:ATTENDED]->(:Meeting)`. The anchored docs then go back through the
  filtered SQL to pick their best chunk.
- **Fusion:** RRF (k = 60) of the three rankings, then graph expansion of the top seeds (for
  example `NEXT_IN_SERIES` between the three syncs, weight 0.9), and demotion of superseded docs.

Because the question is relational, the agent may also call up to 3 allow-listed graph tools (such
as `decisions` for `org:voltix`). Docs those tools return join the context through a second
ACL-filtered retrieval. The LLM then extracts `Finding{claim, chunk_ids, confidence}` from the
numbered evidence only.

**7. Merge, rerank and source review.** `merge_rerank` dedupes the chunks, scores them with the
cross-encoder against the rewritten query, applies the collaboration threshold, and keeps the top
12. At **`review_sources`** Rahul sees chunks from `COL-MTG-001`, `COL-MTG-002` and `COL-MTG-003`
with previews and scores, and can pin or drop documents.

**8. Synthesis with citations, then verification.** `synthesize` answers only from the merged
chunks, at the lowest temperature of the used categories (0.4 here), with `[n]` markers mapped to
citations. For example:

> Rahul attended all three Voltix renewal syncs: #1 on 2026-09-08 [1], #2 on 2026-10-06 [2] and
> #3 on 2026-11-03 [3], organised by Priya Nair.

`verify` splits the answer into claims and checks each against the chunks it cites. If
faithfulness is below 0.8 it sends the unsupported claims back to `synthesize` once. At
**`review_answer`** Rahul sees the answer, the faithfulness badge and clickable citations. He can
approve, edit the text or reject to regenerate with an instruction.

**9. Recording.** The UI records the query, mode, filters and result ids with
`sessions.record_search` and the answer and cited doc ids with `sessions.record_answer`, so the run
appears in Rahul's history (and in public sessions if he made it public). Telemetry, all under one
`trace_id`, contains a `traces` row, `retrieval_events` with per-stage latency (embed, fts,
semantic, graph_anchor, fuse, expand, rerank, demote), one `agent_steps` row per node with its
hyperparameters and review action, and one `llm_calls` row per LLM call with tokens and latency.
`InstrumentedLLMClient` writes these automatically. 👍/👎 feedback goes to `telemetry.feedback`.

**10. Evaluation of the same query.** `evaluation run` replays `GQ-REL-01` in auto mode as
`rahul.mehta`. It scores the retrieved ids against `relevant_doc_ids` (Precision@k, Recall@k, MRR,
nDCG@10 with the graded relevance), the filters against `expected_filters` (filter-extraction F1)
and the answer with the LLM judge (faithfulness, citation precision). Each result row links to its
`trace_id`.

**The same question as `marco.silva`.** The restricted contractor has none of
`mtg-voltix-renewal` / `sp-legal-contracts` in his access items. The ACL clause removes the
meetings in SQL and the path predicate removes them in Cypher, so the answer is "Not found in
accessible documents." The golden suite checks this behaviour with the `GQ-ACL-*` probes.

---

## 7. Future scope

| Area | What comes next | Hook in the current design |
|---|---|---|
| **Real connectors** | Microsoft 365 (Graph API for mail, Teams, meetings), Slack, GitHub, Confluence and SharePoint connectors | They only need to emit the `SourceMeta` sidecar contract. Ingestion accepts nothing else, so no downstream change |
| **SSO / OIDC** | Replace password login with the company IdP; map group claims to access items | `AuthProvider` protocol (`PasswordAuthProvider` today). The rest of the system only sees `AccessContext` |
| **Better or paid LLMs** | Anthropic, OpenAI or larger open-weight models per tier; a stronger evaluation judge | Provider registry + `LLM_PROVIDER`; tiers (`smart` / `fast`) are the only model vocabulary; `--judge-provider/--judge-model` |
| **GPU serving** | Self-hosted vLLM/TGI or GPU Ollama for private data and lower latency | `docker-compose.gpu.yml`; any OpenAI-compatible endpoint via `LLM_BASE_URL` |
| **Incremental and streaming ingestion** | Webhook or change-feed driven updates instead of batch runs | Ingestion is already idempotent per `content_hash`, with per-doc replace and `--prune` |
| **Corpus quality** | Finish the 88 sample documents that still have templated prose | `sample_data generate` with the LLM; planted facts are inserted by template, so they survive |
| **Fuller evaluation** | Ablation over `fts`, `semantic` and `hybrid+graph+rerank` (the runner implements `hybrid` and `hybrid+graph` today); extraction precision/recall, entity-resolution and link-recall metrics against `data/ground_truth/extractions.yaml` and `planted_links.yaml`; cost tracking per run; a held-out split | Spec'd in [SPEC-evaluation.md](spec/SPEC-evaluation.md); token counts already in `telemetry.llm_calls` |
| **Multi-tenant** | Tenant id on every schema and graph node, per-tenant keys | ACL is already enforced inside queries |
| **Observability dashboards** | Grafana or Metabase on the telemetry views; LangSmith in production | `v_llm_usage_daily`, `v_retrieval_latency`, `v_agent_review_actions`, `v_error_rate` exist |
| **Scaling** | Neo4j clustering or read replicas, a separate API (FastAPI) behind the UI, a worker queue for agent runs | Spec target of 100k docs / 1M edges with the same indexes; UI is a thin layer over module APIs |
| **Open contract gaps** | Typed review payloads (today `PendingReview.payload` is a `dict[str, Any]`); popular searches that respect the viewer's access (today `popular_searches()` takes no `AccessContext` and returns public query text and counts only) | Tracked against the module specs |

---

## Challenge statement (S2)

The original problem statement and requirements, unchanged.

### Problem Statement - S2
Gen AI for Enterprise Documents

A company drowning in unstructured
content (contracts, reports, SOPs,
emails) needs AI to extract, classify,
summarize, or answer questions.

### Problem Description
My company has unstructured data falling into and limited to the following categories -
a. Collaboration - Emails, Teams Channels, Meeting Summaries
b. Enterprise - Contracts, SOPs, Reports, Design-Docs
c. Knowledge Repositories - Github, Sharepoint, Confluence

We want to create an application for our internal users so that they can -
1. Get filtered documents based on their semantic/fts search query.
2. Get summarised answers (with attached references) for their semantic queries based on the documents.

This we need to deliver by setting up a Knowledge Graph to efficiently query the network of documents (connected based on metadata-tags generated) and feeding this to a well coordinated Agentic AI workflow (with RAG if required) to efficiently query and process all the information recieved from documents corresponding to filtered doc-ids. The Agentic flow should be state-managed and users should be able to revert/modify at any step or jump to any previous step.

### Application Features
1. SSO based Auth for our company's internal users. Currently support Username/Password based Auth since we don't have SSO in place. Store the Auth records in DB.
2. For every user, we get information on access to specfic Email groups, Teams channels, Meetings, Github repos, Sharepoint folders, Confluence pages, etc. through a common portal which maps users to these access-items (We assume it to be stored efficiently in a table for now).
3. Users can do private/public searches on this tool. Private creating a session only visible to them and public session being visible to everyone.
4. Users get to see most common public searches, their search history / summarizations.
5. On every session, users get to select/adjust filders like Author, Date, Scope (Global/Team/Personal), File format, etc. and on the basis of that query/summarize results.
6. While using agents to query/summarize results, they get to do Human In The Loop modifications (/Auto-Approve). The queries cannot go out of scope of professional usage.
7. On the basis of type of document/data category(a/b/c from previous section), one of the agent decides on hyperparameter configs adjuting to sensitivity of doc type. eg. for team channels users might need less specific results, but for contracts/reports/SOPs users will require deterministic/precise results.

### Interfaces
1. Login Page
2. Home Page -
* On the left pane, we show User history, where user can select any of previous history to continue search on. It also gives a button to start a new session.
* On the right/main pane, user get to select the filters(Author/Date/Scope/File-Format), and run seach based on toggle button selections - Public/Private, Semantic/FTS. Then they get an option to further generate a summary if required by them. For the Agentic flow they get to see the main steps and intermediate results and give commands on each step / auto-approve (They also get to jump to any previous step and resume from their i.e. state-mangement). On the right pane itself, user also get option to add file to specifically run their search/summarization on.

### Assumptions
1. Data is already dumped into a local folder and extracted from that to create KNowlege Graph / Vector DB.
2. Authentication is done based on an auth table in the DB (since we don't have cloud setup)

### Tech Stack
* Python (with Ollama, Langgraph, Langsmith, Streamlit)
* SQL
* Cypher
* Neo4J
* Postgres (with tsvector, pgvector)
* Docker


### Additional Requirements
1. Create sample unstructured data of each type dumped into a local folder (assumably from Teams Graph APIs/Sharepoint/Github/Confluence). Assume email threads are summarized and stored properly and likewise for all data categories.
2. Create test runners on sample queries (at least 20) and build proper inferencing mechanism to test the LLM answers. Select the right metrics for it. These will be used in the end for demo.
3. Create proper telemetry, model analytics tables/dumps so that we can trace logs and model performances. Also record Precision@k,
Recall@k, and faithfulness for RAG.
4. Application built is robust, efficient, scalable and follows strict development design rules.

---

## Further reading

- [WRITEUP.md](WRITEUP.md): technical write-up (problem, algorithm decisions with rejected alternatives, results, error analysis, limitations)
- [CAPABILITY-MAP.md](CAPABILITY-MAP.md): module index, dependency rules and scope tiers
- [spec/SPEC.md](spec/SPEC.md): project-wide spec (stack, commands, structure, testing, boundaries)
- [spec/DATA-MODEL.md](spec/DATA-MODEL.md): every searchable field and every graph node and relationship
- `spec/SPEC-<module>.md`: one spec per module
- [DEV-GUIDE.md](DEV-GUIDE.md) and [AGENTS.md](AGENTS.md): branching, commits, reviews, releases
- [docs/demo-script.md](docs/demo-script.md): the 15-minute demo walkthrough
