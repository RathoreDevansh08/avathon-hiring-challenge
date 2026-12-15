# Data Model: Document Metadata and Knowledge Graph

Status: **Approved** (2026-12-15) · Shared contract used by: `sample-data` (produces), `ingestion` (stores), `retrieval` (queries), `agent-workflow` (extracts filters from questions), `ui` (filters), `evaluation` (measures)

This file defines **every field a user can search by** and **every relationship the graph holds**. If a user can say it in a query ("meetings Rahul attended about Voltix last month"), there must be a field or an edge here that answers it, plus an index that answers it fast.

## 1. Principles

1. **Three kinds of metadata, never mixed up.** Each value carries `source` provenance:
   - `system`: comes from the source system (Graph API, GitHub, Confluence). For example: sender, attendees, channel, created date, PR state. Trusted, exact, used for hard filters.
   - `extracted`: an LLM read the content. For example: topics, mentioned projects, action items, decisions, deadlines. Has `confidence` and an **evidence span** (char offsets in the text). An extracted item whose evidence span doesn't contain the claimed value is dropped.
   - `derived`: computed. For example: semantic-similarity links, meeting-series order, the "latest version" flag.
2. **Canonical ids for everything that can be named.** People, teams, projects, organizations, systems, topics and containers resolve to one id. "Priya", "P. Nair" and `priya.nair@avathon.example` are all `person:priya.nair`. "Voltix", "Voltix Ltd" and "VLX" are all `org:voltix`.
3. **Postgres is the source of truth. Neo4j is a projection.** Every node and edge in Neo4j can be rebuilt from Postgres rows (`ingestion graph-sync`). Filters run in SQL, in the same query as vector/FTS search. Multi-hop relationship questions run in Cypher. Both apply the same ACL.
4. **Every searchable field has three things:** a column/array in Postgres with an index, a node or edge in Neo4j, and a filter in `SearchFilters` (retrieval) that `understand_query` (agent) can fill from natural language.

## 2. Document types

`sub_type` is the precise document type. `category` (a/b/c) is derived from it. `event_at` is the one date that answers "when did this happen" for each type. It is the default date for date filters.

| sub_type | category | source_system | `event_at` means | People roles available | Type-specific attributes |
|---|---|---|---|---|---|
| `email_thread` | collaboration | outlook | last message sent | sender, recipient, cc, mentioned | subject, mailbox_group, message_count, has_attachments |
| `teams_thread` | collaboration | teams | last message posted | participant (spoke), mentioned | channel, team, message_count, reply_count |
| `meeting` | collaboration | teams_meetings | meeting start | organizer, attendee, absentee, presenter, mentioned | series_id, occurrence_no, duration_min, location, agenda[]; *extracted:* decisions, action_items |
| `contract` | enterprise | sharepoint | effective date | owner, signatory, approver | contract_type (msa/sow/nda/maintenance/license), counterparty (org id), value_amount, currency, effective_date, expiry_date, renewal_notice_days, auto_renew, status (draft/active/expired/terminated) |
| `sop` | enterprise | sharepoint / confluence | effective date | owner (process owner), author, approver | version, status (draft/active/retired), process_area, review_due |
| `report` | enterprise | sharepoint | period end | author, reviewer | report_type (ops_monthly/incident/audit/financial/project_status), period_start, period_end, kpis{name: value} |
| `design_doc` | enterprise | confluence / sharepoint | last status change | author, reviewer, approver | status (proposed/approved/superseded/rejected), version, components[] |
| `github_readme` | knowledge | github | last commit | author, contributor | repo, path |
| `github_issue` | knowledge | github | opened (or closed if closed) | author, assignee, mentioned | repo, number, state (open/closed), labels[], milestone |
| `github_pr` | knowledge | github | merged/closed/opened | author, reviewer, assignee, mentioned | repo, number, state (open/merged/closed), labels[], base_branch, files_changed[], closes_issues[] |
| `sharepoint_doc` | knowledge | sharepoint | last modified | author, last_editor | site, folder_path, version |
| `confluence_page` | knowledge | confluence | last modified | author, contributor, last_editor | space, page_path, parent_page_id, labels[], version |

## 3. Source metadata contract (sidecar `.meta.json`)

This contract is what a real connector would deliver. `sample-data` produces it, and `ingestion` accepts nothing else. It is a Pydantic **discriminated union on `sub_type`**: common fields plus a typed `attributes` object per type. Code: `knowledge_assistant.sample_data.contracts.SourceMeta`.

**Common fields (all types)**

| Field | Type | Notes |
|---|---|---|
| `doc_id` | str | stable, unique, e.g. `COL-MTG-012` |
| `sub_type`, `title`, `source_system`, `source_url` | str | `source_url` is a deep link shown in results |
| `format` | enum | pdf, docx, md, json, html, txt |
| `container` | `{kind, id}` | channel / mailbox_group / meeting_series / repo / sharepoint_folder / confluence_space. Usually also an access item |
| `access_item_ids` | list[str] | ACL, at least 1 |
| `owning_team` | str | team id |
| `people` | list[`{person, role, attrs?}`] | role ∈ the type's roles (§2). `person` = username, email or external contact id. `attrs` e.g. `{"attended": false}`, `{"required": true}` |
| `created_at`, `updated_at`, `event_at` | datetime (UTC) | |
| `thread_id` / `series_id` | str? | conversation thread / recurring meeting series |
| `parent_id` | str? | e.g. Confluence parent page, issue for a sub-task |
| `version`, `supersedes` | str?, doc_id? | version chains |
| `attachments` | list[doc_id] | email/meeting attachments that are themselves docs |
| `references` | list[doc_id] | explicit links the source system knows about (hyperlinks, "closes #12") |
| `language`, `sensitivity` | str, enum | sensitivity ∈ public/internal/confidential/restricted |
| `attributes` | typed per sub_type | §2 last column |

Example (meeting):
```json
{"doc_id": "COL-MTG-012", "sub_type": "meeting", "title": "Voltix renewal sync #3",
 "source_system": "teams_meetings", "format": "md",
 "container": {"kind": "meeting_series", "id": "series-voltix-renewal"},
 "access_item_ids": ["mtg-voltix-renewal"], "owning_team": "legal-procurement",
 "people": [{"person": "priya.nair", "role": "organizer"},
            {"person": "rahul.mehta", "role": "attendee", "attrs": {"required": true, "attended": true}},
            {"person": "ext:j.okafor@voltix.example", "role": "attendee", "attrs": {"attended": true}},
            {"person": "anna.berg", "role": "absentee"}],
 "created_at": "2026-02-10T09:00:00Z", "updated_at": "2026-02-10T10:05:00Z", "event_at": "2026-02-10T09:00:00Z",
 "series_id": "series-voltix-renewal", "attachments": ["ENT-CON-003"], "references": [],
 "sensitivity": "confidential",
 "attributes": {"occurrence_no": 3, "duration_min": 45, "location": "Teams", "agenda": ["Notice period", "Pricing"]}}
```

## 4. Extracted metadata (LLM, per document)

Extraction is one structured LLM call per doc (fast tier, temperature 0). Output is cached by `content_hash`. Every item needs an evidence span. The schema depends on the type:

| Field | All types | Collaboration types + design docs only |
|---|---|---|
| `topics` (≤ 8, mapped to the controlled vocabulary) | ✓ | |
| `entities_mentioned` `[{name, type: project\|org\|system\|component\|product\|location, span}]` | ✓ | |
| `people_mentioned` `[{name, span}]` | ✓ | |
| `doc_mentions` `[{text, span}]` (titles, doc ids, `#123`, "the Voltix contract") | ✓ | |
| `key_dates` `[{kind: deadline\|renewal\|go_live\|incident\|review, date, span}]` | ✓ | |
| `summary_1line` | ✓ | |
| `decisions` `[{text, decided_by?, span}]` | | ✓ |
| `action_items` `[{text, owner?, due?, status: open\|done, span}]` | | ✓ |

**Resolution** (`ingestion/resolve.py`) runs after extraction. It turns names into canonical ids in this order:
1. Exact id, email or username.
2. Exact alias (case-insensitive) from the registries.
3. Neo4j full-text index on names + aliases with a score above the threshold, within the same type.
4. Embedding similarity ≥ 0.85 within the same type.
5. Otherwise a new node with `provisional=true`, listed in the ingestion report for review.

Registries:
- people: `identity.users` + `data/seed/external_contacts.yaml`, with aliases
- organizations, projects, systems and components: `data/seed/entities.yaml`, with aliases
- topics: `ingestion/vocabulary.yaml`

## 5. Document-to-document links

Links come from three sources. Each is stored with `source`, `confidence` and the `evidence` that produced it.

| Link type | Direction | Produced by | Example |
|---|---|---|---|
| `REFERENCES` | A → B | system `references` + resolved `doc_mentions` | Confluence page hyperlinks an SOP |
| `ATTACHED` | email/meeting → doc | system `attachments` | Contract attached to a renewal email |
| `REPLY_TO` / `IN_THREAD` | message doc → thread | system `thread_id` | Email thread chain |
| `NEXT_IN_SERIES` | meeting n → meeting n+1 | derived from `series_id` + `occurrence_no` | Weekly ops sync |
| `SUPERSEDES` | new → old | system `supersedes` / version chain | SOP v2 → v1 |
| `CLOSES` | PR → issue | system `closes_issues` | PR #41 closes issue #37 |
| `DISCUSSES` | collaboration doc → enterprise/knowledge doc | resolved `doc_mentions` from a collaboration doc (rule by type pair) | Teams thread debating a contract clause |
| `IMPLEMENTS` | github/confluence → design_doc/sop/contract | resolved mention from knowledge → enterprise (rule by type pair) | README implementing the renewal-reminder design |
| `FOLLOWS_UP` | doc → earlier doc | extracted ("as discussed in…", "following up on…") + same thread/series | Email following up on a meeting |
| `SIMILAR_TO` | A ↔ B | derived: doc-embedding cosine ≥ 0.85, top 3 per doc | Near-duplicate or overlapping reports |

The link type for a resolved mention is chosen **by rule from the (source type, target type) pair**, which needs no LLM call. Collaboration → enterprise is `DISCUSSES`. Knowledge → enterprise is `IMPLEMENTS`. Anything else is `REFERENCES`.

## 6. Postgres storage (schema `docs`, owned by `ingestion`)

```
documents      doc_id pk, sub_type, category, title, source_system, source_url, format, language,
               container_kind, container_id, owning_team, sensitivity,
               created_at, updated_at, event_at, version, is_latest bool, thread_id, series_id, parent_id,
               access_item_ids text[],                         -- ACL
               person_ids text[], topic_ids text[], entity_ids text[],   -- denormalized for 1-query filtering
               attributes jsonb, summary_1line, content_hash, owner_user_id, session_id, ingested_at
people         person_id pk, username null, display_name, email, aliases text[], is_external, org_id null, team_id null
entities       entity_id pk, type, name, aliases text[], provisional bool
topics         topic_id pk, label, aliases text[]
doc_people     doc_id, person_id, role, attrs jsonb, source            pk(doc_id, person_id, role)
doc_entities   doc_id, entity_id, role (subject|party|counterparty|mentioned), source, confidence
doc_topics     doc_id, topic_id, source, confidence
doc_dates      doc_id, kind (created|updated|event|effective|expiry|renewal|due|review_due|period_start|period_end|merged|deadline|go_live|incident), at, source
doc_links      src_doc_id, dst_doc_id, type, source, confidence, evidence  pk(src, dst, type)
action_items   id, doc_id, text, owner_person_id null, due date null, status, span
decisions      id, doc_id, text, decided_by_person_id null, decided_at, span
chunks         chunk_id, doc_id, ord, text, section_path, char_start, char_end,
               speakers text[], event_at,                      -- message-level, for "what did Rahul say about X"
               embedding vector(384), tsv tsvector (generated)
```

**Indexes**
- GIN on `access_item_ids`, `person_ids`, `topic_ids` and `entity_ids` (array `&&` / `@>`).
- GIN `jsonb_path_ops` on `attributes`.
- btree on `(category, event_at)`, `(sub_type, event_at)`, `container_id`, `owning_team`, `doc_dates(kind, at)`, `doc_people(person_id, role)`, `action_items(owner_person_id, status, due)`.
- HNSW on `chunks.embedding` and GIN on `chunks.tsv`. GIN on `chunks.speakers`.

**Why the denormalized arrays:** a filter like "person X in any role + topic Y + last month" is answered by array operators in the **same SQL statement** as the vector/FTS ranking. No joins are needed, so filtered search stays one round trip. Role-specific filters ("X *attended*") use `doc_people`. Because the filters are selective, vector queries use pgvector's iterative index scan (`hnsw.iterative_scan = relaxed_order`). That way a strict filter doesn't starve HNSW recall.

## 7. Neo4j graph (projection of §6)

**Nodes** (label → key → indexed properties)

| Label | Key | Indexed / notable properties |
|---|---|---|
| `Document` + one type label (`:Email`, `:TeamsThread`, `:Meeting`, `:Contract`, `:SOP`, `:Report`, `:DesignDoc`, `:Readme`, `:Issue`, `:PullRequest`, `:SharePointDoc`, `:ConfluencePage`) | `doc_id` | `category`, `sub_type`, `event_at`, `is_latest`, `status`, **`access_item_ids`** (list, for ACL during traversal), `title` (full-text) |
| `Person` | `person_id` | `display_name`, `aliases` (full-text), `is_external` |
| `Team` | `team_id` | |
| `Organization` / `Project` / `System` / `Component` / `Product` / `Location` | `entity_id` | `name`, `aliases` (full-text), `provisional` |
| `Topic` | `topic_id` | `label`, `degree` |
| `Container` (`:Channel`, `:Mailbox`, `:MeetingSeries`, `:Repository`, `:Folder`, `:Space`) | `container_id` | `kind`, `name`. The same id as the access item where one exists |
| `Thread` | `thread_id` | |
| `ActionItem` | `id` | `status`, `due`, `access_item_ids` (inherited from its doc) |
| `Decision` | `id` | `decided_at`, `access_item_ids` (inherited) |

**Relationships**

| Group | Relationship | Properties |
|---|---|---|
| People ↔ docs | `(Person)-[:AUTHORED\|CONTRIBUTED\|EDITED]->(Document)` | `source` |
| | `(Person)-[:SENT]->(Email)`, `(Email)-[:SENT_TO {kind: to\|cc}]->(Person)` | |
| | `(Person)-[:ORGANIZED\|ATTENDED\|PRESENTED]->(Meeting)`, `(Person)-[:INVITED {attended:false}]->(Meeting)` | `required` |
| | `(Person)-[:POSTED_IN]->(TeamsThread)` | `message_count` |
| | `(Person)-[:REVIEWED\|APPROVED\|SIGNED\|OWNS\|ASSIGNED]->(Document)` | |
| | `(Document)-[:MENTIONS_PERSON]->(Person)` | `confidence` |
| People ↔ org | `(Person)-[:MEMBER_OF]->(Team)`, `(Person)-[:WORKS_FOR]->(Organization)` (external) | |
| | `(Person)-[:WORKS_ON]->(Project)` | derived: ≥ 2 docs about the project with the person in a role, with a `weight` |
| Docs ↔ entities | `(Document)-[:ABOUT]->(Project\|System\|Component\|Product)` | `role: subject\|mentioned`, `confidence` |
| | `(Contract)-[:PARTY {role: counterparty\|vendor\|customer}]->(Organization)`, `(Document)-[:MENTIONS_ORG]->(Organization)` | |
| | `(Document)-[:HAS_TOPIC]->(Topic)` | `confidence` |
| Docs ↔ structure | `(Document)-[:IN]->(Container)`, `(Container)-[:OWNED_BY]->(Team)`, `(Document)-[:IN_THREAD]->(Thread)`, `(Document)-[:OWNED_BY]->(Team)` | |
| Docs ↔ docs | every link type in §5 | `source`, `confidence` |
| Docs ↔ outcomes | `(Meeting\|Email\|TeamsThread\|DesignDoc)-[:DECIDED]->(Decision)`, `-[:HAS_ACTION]->(ActionItem)-[:ASSIGNED_TO]->(Person)`, `(Decision\|ActionItem)-[:ABOUT]->(Project\|System\|Organization)` | |
| ACL | `(Document)-[:VISIBLE_VIA]->(Container)` | kept for analytics. Traversal uses the `access_item_ids` property instead (no extra hop) |

**Constraints and indexes:**
- Uniqueness on every key.
- Range indexes on `Document.event_at`, `Document.sub_type`, `ActionItem.due`.
- Full-text indexes: `docTitles` on `Document.title`; `names` on `Person.display_name|aliases`, all entity `name|aliases` and `Topic.label|aliases`.

## 8. What users can ask → how it's answered

| User says (examples) | Resolved filter / pattern | Where |
|---|---|---|
| "emails **from** Priya **last week**" | people `{priya.nair: [sender]}`, sub_types `[email_thread]`, date `event` range | SQL (`doc_people`, `event_at`) |
| "meetings **Rahul attended** about **Voltix**" | people `{rahul.mehta: [attendee]}`, entities `[org:voltix]`, sub_types `[meeting]` | SQL |
| "contracts **expiring before June**" | sub_types `[contract]`, date `{kind: expiry, to: 2026-06-01}` | SQL (`doc_dates`) |
| "**active** SOPs for **outage handling**" | sub_types `[sop]`, attributes `{status: active}`, topics `[outage-handling]`, `latest_only` | SQL |
| "what did Anna say in **#grid-ops** about the inverter firmware" | containers `[chan:grid-ops]`, speakers `[anna.berg]`, entities `[sys:inverter-firmware]` | SQL (chunk `speakers`) |
| "**open PRs** that **implement** the billing design" | sub_types `[github_pr]`, attributes `{state: open}`, related `{doc: <billing design>, link: IMPLEMENTS}` | Cypher template |
| "**everything related to** the Voltix contract" | related `{doc: ENT-CON-003, hops ≤ 2}` | Cypher template |
| "what was **decided** about Project Atlas in Q1" | decisions about `proj:atlas`, `decided_at` in Q1 | Cypher template |
| "**my open action items** due this week" | action items `owner = ctx.user`, status open, due range | SQL (`action_items`) |
| "**who worked on** Atlas / who should I ask about X" | people via `WORKS_ON` / roles on docs about X | Cypher template |
| "the **previous meeting** in this series", "**latest version**" | `NEXT_IN_SERIES` / `is_latest` / `SUPERSEDES` | Cypher / SQL |

## 9. Graph query templates (retrieval API)

The LLM never writes Cypher. Retrieval exposes a fixed set of parameterized templates. Each applies the ACL and returns doc ids plus the paths it followed:

| Template id | Parameters | Returns |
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

**Traversal rules (correctness and efficiency):**
- **ACL on every Document and outcome node on the path**: `all(n IN nodes(p) WHERE NOT (n:Document OR n:ActionItem OR n:Decision) OR any(a IN n.access_item_ids WHERE a IN $acl))`. A path through a doc the user can't see is discarded, so its existence or linkage never leaks.
- **Supernode guard:** don't expand through a `Topic`, `Organization` or `Container` with degree > 50. Shared-topic weight is IDF-scaled (`1 / log(1 + degree)`), so generic topics like "update" don't link everything.
- **Bounded work:** ≤ 3 hops, `LIMIT` per hop, query timeout 2 s. Templates are covered by `PROFILE`-checked tests that assert index use (no `AllNodesScan`).

## 10. Consistency and scale

- **Per-document replace:** re-ingesting a doc deletes its rows and outgoing edges in PG and Neo4j, then writes them fresh (one PG transaction, then a batched graph `UNWIND` write). Incoming links from other docs are kept.
- `ingestion graph-sync [--verify]` rebuilds or checks the projection. `--verify` compares node and edge counts per type and a hash of edge lists against PG, and exits 1 on drift.
- Batch writes use `UNWIND` in batches of 1000.
- **Scale target:** the design must hold at 100k docs / 1M edges with the same indexes. A stretch `scale-smoke` test loads synthetic nodes at that size and checks template latency.
