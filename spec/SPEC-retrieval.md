# Spec: retrieval

Module id: `retrieval` · Package: `knowledge_assistant.retrieval` · Depends on: ingestion, identity, telemetry · Status: **Approved** (2026-12-15)

## Objective

Return the most relevant documents and chunks for a query that the user is allowed to see, honoring the user's filters. It serves two consumers: the UI's **document search** (ranked doc list with snippets) and the agent's **context retrieval** (ranked chunks with citation anchors).

## Contract

All field names and values come from [DATA-MODEL.md](DATA-MODEL.md). Every filter has an index behind it (DATA-MODEL §6).

```python
class PersonFilter(BaseModel):
    person_id: str                          # canonical (resolved) id
    roles: list[Role] = []                  # [] = any role; e.g. [sender], [attendee], [assignee, reviewer]

class DateFilter(BaseModel):
    kind: DateKind = "event"                # event|created|updated|effective|expiry|renewal|due|review_due|period_end|merged|deadline…
    from_: date | None = None
    to: date | None = None

class RelatedFilter(BaseModel):
    doc_id: str
    link_types: list[LinkType] = []         # [] = any; e.g. [IMPLEMENTS], [DISCUSSES, REFERENCES]
    hops: int = 1                           # 1..3

class SearchFilters(BaseModel):
    people: list[PersonFilter] = []         # AND across entries; "authors" from the README = role author
    dates: list[DateFilter] = []            # AND across entries
    scope: Literal["global", "team", "personal"] = "global"
    formats: list[str] = []                 # pdf, docx, md, json, html, txt
    categories: list[Category] = []         # collaboration | enterprise | knowledge
    sub_types: list[SubType] = []           # email_thread, meeting, contract, sop, github_pr, …
    source_systems: list[str] = []
    containers: list[str] = []              # channel / mailbox / meeting series / repo / folder / space ids
    teams: list[str] = []                   # owning team
    topics: list[str] = []                  # topic ids
    entities: list[str] = []                # org/project/system/component/product/location ids
    speakers: list[str] = []                # chunk-level: who said it (email/teams/meeting)
    attributes: dict[AttrKey, AttrValue] = {}   # allow-listed typed keys only: contract.status, github.state, labels, sop.status, report.report_type, …
    sensitivity: list[Sensitivity] = []
    latest_only: bool = False               # drop superseded versions
    related: RelatedFilter | None = None    # graph-constrained candidate set
    doc_ids: list[str] = []                 # restrict to a candidate set (agent "summarize these")
    session_id: UUID | None = None          # include that session's uploads

class SearchRequest(BaseModel):
    query: str                              # 1..500 chars
    mode: Literal["semantic", "fts", "hybrid"] = "hybrid"
    filters: SearchFilters = SearchFilters()
    k: int = 10                             # 1..50
    graph_expand: bool = False
    rerank: bool = False
    min_score: float | None = None

def search_documents(req: SearchRequest, ctx: AccessContext) -> DocumentResults   # doc-level, with snippets
def retrieve_chunks(req: SearchRequest, ctx: AccessContext) -> ChunkResults       # chunk-level, for RAG
def list_filter_options(ctx: AccessContext) -> FilterOptions                     # values (with counts) for every filter, visible to ctx only
def resolve_mentions(text: str, ctx: AccessContext) -> list[ResolvedRef]          # "Priya", "Voltix", "#grid-ops", "the Atlas design doc" → canonical ids + type + confidence
def graph_query(template: TemplateId, params: dict, ctx: AccessContext) -> GraphResult  # DATA-MODEL §9 templates; docs + people + outcomes + paths
def list_action_items(ctx, *, owner=None, status=None, due=None, entities=()) -> list[ActionItemView]
def list_decisions(ctx, *, entities=(), dates=None, containers=()) -> list[DecisionView]
```

Each result carries `doc_id, title, sub_type, category, source_system, source_url, format, people (role → names), event_at, container, topics, entities, score, match: {fts_rank?, vector_sim?, graph_path?, graph_anchor?, rerank?}`. Document results also carry `snippet` (`ts_headline` for FTS, best chunk otherwise). Chunk results also carry `chunk_id, text, section_path, char_start, char_end`.

## Behavior

- **ACL first:** the SQL `WHERE` always includes `access_item_ids && :ctx_items` (or `owner_user_id = :uid AND session_id = :sid` for uploads). The ACL is applied in every Cypher query too. No code path returns a row before the ACL is applied.
- **Scope:** `global` means all docs the ACL allows. `team` adds `team = ANY(ctx.team_ids)`. `personal` adds `:person_id = ANY(person_ids)`, meaning the user has any role on the doc: author, sender, recipient, attendee, assignee, reviewer, mentioned…
- **Filters in one statement:** all metadata filters compile (with SQLAlchemy expressions) into the **same SQL statement** as the FTS or vector ranking:
  - array operators on the denormalized `person_ids/topic_ids/entity_ids/access_item_ids`
  - `EXISTS` on `doc_people` / `doc_dates` for role- and kind-specific filters
  - `jsonb @>` for the allow-listed attributes
  - `chunks.speakers` for speaker filters

  `related` is resolved first via the `related_docs` graph template into a doc-id set, then applied as a filter.
- **FTS:** `websearch_to_tsquery('english', q)` on `chunks.tsv`, ranked by `ts_rank_cd`. Doc score = max chunk score.
- **Semantic:** query embedding (`kind="query"`) and cosine distance via HNSW (`SET LOCAL hnsw.ef_search = 80`, `hnsw.iterative_scan = relaxed_order` so selective filters don't starve recall). Filters are applied in the same query. Over-fetch `k*4` chunks, then aggregate to docs.
- **Graph-anchored ranking (third signal):** when the query mentions resolvable people, entities, containers or docs (`resolve_mentions`), the `docs_by_entity` / `docs_by_person` / `related_docs` templates produce a third ranking. This catches documents linked to the named thing even when the wording differs.
- **Hybrid:** Reciprocal Rank Fusion (k=60) of the FTS, semantic and (when present) graph-anchored rankings.
- **Graph expansion (optional):** take the top-5 seed docs and collect neighbors within ≤ 2 hops over the DATA-MODEL §5 doc links plus shared `Topic`/entity nodes. Rules:
  - The same filters apply to neighbors.
  - ACL is checked on **every** Document/ActionItem/Decision node on the path, using the `access_item_ids` property (DATA-MODEL §9).
  - The supernode guard applies, with IDF-scaled topic weight.
  - Score = seed score × 0.5^hops × edge weight. Weights: REFERENCES/ATTACHED/CLOSES/IMPLEMENTS 1.0, DISCUSSES/FOLLOWS_UP/IN_THREAD/NEXT_IN_SERIES 0.9, shared entity 0.8, SIMILAR_TO 0.7, shared topic 0.6 × IDF.

  `graph_path` is returned for explainability, e.g. "Voltix ← PARTY ← ENT-CON-003 ← DISCUSSES ← COL-TMS-017".
- **Graph templates:** `graph_query` runs only the fixed, parameterized templates in DATA-MODEL §9. The LLM never writes Cypher. Each template has a 2 s timeout, per-hop `LIMIT`s and an ACL predicate.
- **Rerank (optional):** cross-encoder over the top `max(3k, 30)` chunks. The final order uses the reranker score.
- **Superseded docs:** if `(new)-[:SUPERSEDES]->(old)` and both match, demote the old doc (×0.5).
- Every call is `@traced` and writes a `retrieval_events` row with per-stage latencies.

## Success Criteria

- [ ] **ACL property test:** for every seed user × every golden query × every mode × every graph template, 0 results, paths, people-via-docs or outcomes fall outside the user's access items. A path through an invisible doc is never returned.
- [ ] Every filter in `SearchFilters` works on its own and combined with others (integration tests on the fixture corpus). The test is generated from the DATA-MODEL §2 table, so a new role or attribute without a filter test fails CI.
- [ ] Every example in DATA-MODEL §8 has an integration test that returns the expected docs.
- [ ] `resolve_mentions` resolves ≥ 90% of the alias mentions in the golden queries to the right id.
- [ ] Each graph template passes a `PROFILE` test with no `AllNodesScan` and no expansion through supernodes.
- [ ] Latency on the full corpus (warm): FTS p95 < 150 ms, semantic/hybrid p95 < 400 ms, graph templates p95 < 300 ms, hybrid + graph + rerank p95 < 1.5 s.
- [ ] RRF, scoring decay and supersede demotion are pure functions with unit tests.
- [ ] Hybrid Recall@10 ≥ semantic-only Recall@10 on the golden set (checked in evaluation).

## Boundaries (module-specific)

- Never: build SQL by string concatenation with user input. Use bound parameters or SQLAlchemy expressions only.
- Ask first: adding a new search backend (e.g. OpenSearch).
