# Spec: retrieval

Module id: `retrieval` · Package: `knowledge_assistant.retrieval` · Depends on: ingestion, identity, telemetry · Status: **Approved** (2026-12-15)

## Objective

Return the most relevant documents and chunks for a query that the user is allowed to see, honoring the user's filters. It serves two consumers: the UI's **document search** (ranked doc list with snippets) and the agent's **context retrieval** (ranked chunks with citation anchors).

## Contract

```python
class SearchFilters(BaseModel):
    authors: list[str] = []                 # usernames
    date_from: date | None = None
    date_to: date | None = None
    scope: Literal["global", "team", "personal"] = "global"
    formats: list[str] = []                 # pdf, docx, md, json, html, txt
    categories: list[Category] = []         # collaboration | enterprise | knowledge
    source_systems: list[str] = []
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
def list_filter_options(ctx: AccessContext) -> FilterOptions                     # authors/formats/date range visible to ctx
```

Each result carries `doc_id, title, category, source_system, format, authors, created_at, score, match: {fts_rank?, vector_sim?, graph_path?, rerank?}`. Document results also carry `snippet` (`ts_headline` for FTS, best chunk otherwise). Chunk results also carry `chunk_id, text, section_path, char_start, char_end`.

## Behavior

- **ACL first:** the SQL `WHERE` always includes `access_item_ids && :ctx_items` (or `owner_user_id = :uid AND session_id = :sid` for uploads). The ACL is applied in every Cypher query too. No code path returns a row before the ACL is applied.
- **Scope:** `global` means all docs the ACL allows. `team` adds `team = ANY(ctx.team_ids)`. `personal` adds `:username = ANY(authors)` OR a doc visible via an access item of kind `email_group|meeting` where the user is a direct member.
- **FTS:** `websearch_to_tsquery('english', q)` on `chunks.tsv`, ranked by `ts_rank_cd`. Doc score = max chunk score.
- **Semantic:** query embedding (`kind="query"`) and cosine distance via HNSW (`SET LOCAL hnsw.ef_search = 80`). Filters are applied in the same query. Over-fetch `k*4` chunks, then aggregate to docs.
- **Hybrid:** Reciprocal Rank Fusion (k=60) of FTS and semantic rankings.
- **Graph expansion (optional):** take the top-5 seed docs and run Cypher to collect neighbors within ≤ 2 hops via `TAGGED|MENTIONS|REFERENCES|IN_THREAD`, restricted to `VISIBLE_VIA` access items in the ctx and to the same filters. Score = seed score × 0.5^hops × edge weight (REFERENCES 1.0, MENTIONS 0.8, TAGGED 0.6). `graph_path` is returned for explainability.
- **Rerank (optional):** cross-encoder over the top `max(3k, 30)` chunks. The final order uses the reranker score.
- **Superseded docs:** if `(new)-[:SUPERSEDES]->(old)` and both match, demote the old doc (×0.5).
- Every call is `@traced` and writes a `retrieval_events` row with per-stage latencies.

## Success Criteria

- [ ] **ACL property test:** for every seed user × every golden query × every mode, 0 results fall outside the user's access items.
- [ ] Every filter works on its own and combined with others (integration tests on the fixture corpus).
- [ ] Latency on the full corpus (warm): FTS p95 < 150 ms, semantic/hybrid p95 < 400 ms, hybrid + graph + rerank p95 < 1.5 s.
- [ ] RRF, scoring decay and supersede demotion are pure functions with unit tests.
- [ ] Hybrid Recall@10 ≥ semantic-only Recall@10 on the golden set (checked in evaluation).

## Boundaries (module-specific)

- Never: build SQL by string concatenation with user input. Use bound parameters or SQLAlchemy expressions only.
- Ask first: adding a new search backend (e.g. OpenSearch).
