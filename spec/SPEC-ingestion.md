# Spec: ingestion

Module id: `ingestion` · Package: `knowledge_assistant.ingestion` · Depends on: platform, telemetry, sample-data · Status: **Approved** (2026-12-15)

## Objective

Turn the raw corpus into three queryable indexes: **vector** (pgvector), **full-text** (tsvector) and a **knowledge graph** (Neo4j). Documents are connected through LLM-generated metadata tags and entities. Ingestion is idempotent and incremental, and it is also used for single-file uploads into a session.

## Pipeline

```
discover (file + .meta.json) → parse → normalize → chunk → embed → upsert PG (docs, chunks)
                                                 └→ tag (LLM, fast tier) → upsert PG tags → upsert Neo4j graph
```

1. **Parse**: `.md/.txt` (as-is), `.json` (email/teams/github schemas → text with speaker/date headers), `.html` (`selectolax` → text, keep headings), `.pdf` (`pypdf`), `.docx` (`python-docx`, keep headings and tables).
2. **Chunk**: structure-aware. Split on headings or messages first, then pack to about 400 tokens with 60-token overlap. Each chunk keeps `section_path` and `char_start/char_end` for citations. Email/Teams: one chunk per message group (about 5 messages).
3. **Embed**: `Embedder.embed(kind="passage")` in batches of 64.
4. **Tag**: one LLM call per doc (fast tier, temperature 0, structured output):
   `{topics: [≤8 normalized slugs], entities: [{name, type: person|project|vendor|system|org}], doc_type, summary_1line, sensitivity: public|internal|confidential}`.
   Tags are normalized (lowercase, slug, singular) and mapped to a controlled vocabulary in `ingestion/vocabulary.yaml` when similar (cosine ≥ 0.85 on tag embeddings), otherwise added as new.
5. **Graph upsert** (Cypher `MERGE`, batched with `UNWIND`).

### Postgres (schema `docs`)
- `documents(doc_id pk, title, category, source_system, sub_type, format, team, authors text[], created_at, updated_at, access_item_ids text[], sensitivity, content_hash, summary_1line, owner_user_id null, session_id null, ingested_at)`
- `chunks(chunk_id pk, doc_id fk, ord, text, section_path, char_start, char_end, embedding vector(384), tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', coalesce(title,'') || ' ' || text)) STORED)`
- `doc_tags(doc_id, tag)`, `doc_entities(doc_id, name, type)`
- Indexes: HNSW on `embedding` (`vector_cosine_ops`, m=16, ef_construction=64), GIN on `tsv`, GIN on `access_item_ids`, `authors`, btree on `created_at`, `category`, `format`.

### Neo4j graph model
Nodes: `Document{doc_id, title, category, sub_type, format, created_at}`, `Person{username}`, `Team{slug}`, `Tag{name}`, `Entity{name, type}`, `Source{system}`, `AccessItem{id}`.
Relationships: `(Person)-[:AUTHORED]->(Document)`, `(Document)-[:OWNED_BY]->(Team)`, `(Document)-[:TAGGED]->(Tag)`, `(Document)-[:MENTIONS]->(Entity)`, `(Document)-[:FROM]->(Source)`, `(Document)-[:VISIBLE_VIA]->(AccessItem)`, `(Document)-[:REFERENCES]->(Document)` (from meta `references` + LLM-detected doc-id/title mentions), `(Document)-[:IN_THREAD]->(Document)`, `(Document)-[:SUPERSEDES]->(Document)`.
Constraints: unique `doc_id`, `Tag.name`, `(Entity.name, Entity.type)`.

### Behavior
- Idempotent: `content_hash` (sha256 of the file + its meta) unchanged → skip. `--force` re-processes. A deleted source file removes the doc from PG and Neo4j (`--prune`).
- Failures are isolated per doc. Failed docs are logged with their reason and summarized at the end, and the run continues. Exit code 1 if any doc failed.
- Concurrency: parse/chunk in a process pool. Embedding is batched. LLM tagging runs with bounded concurrency (4).
- **Upload path (stretch):** `ingest_upload(file, meta, owner_user_id, session_id) -> doc_id`. The doc is visible only to its owner within that session (no access items).

### Public API
`run_ingestion(source_dir, *, force, prune) -> IngestionReport`, `ingest_upload(...)`, `IngestionReport` (counts by status/category, duration, failures).

## Success Criteria

- [ ] Parse + chunk + embed + index of the full corpus takes < 10 min on a laptop CPU. LLM tagging time depends on the provider (local Ollama on CPU is slower) and is reported separately, not gated.
- [ ] Tag results are cached by `content_hash`, so re-ingesting unchanged docs or switching the embedding model never re-runs the LLM. A second run with no changes finishes in < 30 s and processes 0 docs.
- [ ] PG doc count equals the corpus count. Every doc has ≥ 1 chunk, ≥ 1 tag, and an embedding of dim 384.
- [ ] Neo4j: every `Document` has `FROM` and `VISIBLE_VIA` edges. ≥ 90% of docs connect to ≥ 1 other doc via a shared Tag/Entity/REFERENCES.
- [ ] Every planted cross-category fact's docs are connected within 2 hops in the graph.
- [ ] A corrupted PDF in the fixture corpus is reported as failed and does not abort the run.
- [ ] Integration test on a 10-doc fixture (fake LLM + fake embedder) asserts exact PG rows and graph edges.

## Boundaries (module-specific)

- Ask first: changing chunk size/overlap or the embedding model (requires re-ingestion and an eval re-baseline).
- Never: ingest a doc without `access_item_ids` (except session uploads with an owner).
