# Spec: ingestion

Module id: `ingestion` · Package: `knowledge_assistant.ingestion` · Depends on: platform, telemetry, sample-data · Status: **Approved** (2026-12-15) · Data model revision: **Approved** (2026-12-15)

## Objective

Turn the raw corpus into three queryable indexes: **vector** (pgvector), **full-text** (tsvector) and a **knowledge graph** (Neo4j). Every document must be mapped to **every field a user can search by** (people by role, dates by kind, type, container, topics, entities, status…). It must also be linked to every related document, meeting, thread, person and entity, as defined in [DATA-MODEL.md](DATA-MODEL.md). Ingestion is idempotent and incremental, and it is also used for single-file uploads into a session.

## Pipeline

```
discover (file + .meta.json, validated against SourceMeta)
  → parse → normalize → chunk (message-aware: speakers, event_at per chunk) → embed
  → extract (LLM, per sub_type schema, evidence spans)          [cached by content_hash]
  → resolve (people, entities, topics → canonical ids)
  → link (doc→doc edges: system refs, resolved mentions by type-pair rule, series/thread, similarity)
  → write PG (one transaction per doc: documents, chunks, doc_people, doc_entities, doc_topics,
              doc_dates, doc_links, action_items, decisions)
  → project to Neo4j (batched UNWIND; per-doc replace of outgoing edges)
```

1. **Parse**: `.md/.txt` (as-is), `.json` (email/teams/github schemas → text with `[speaker @ time]` headers), `.html` (`selectolax`, keep headings), `.pdf` (`pypdf`), `.docx` (`python-docx`, keep headings and tables).
2. **Chunk**: structure-aware. Split on headings or messages first, then pack to about 400 tokens with 60-token overlap. Each chunk keeps `section_path` and `char_start/char_end` for citations. Email/Teams/meeting transcripts: chunks follow message groups (about 5 messages) and record `speakers[]` and `event_at`.
3. **Embed**: chunks are embedded with `Embedder.embed(kind="passage")` in batches of 64. The doc-level embedding (mean of chunk embeddings) is used only for `SIMILAR_TO` links.
4. **Extract**: one structured LLM call per doc (fast tier, temperature 0) using the schema for its sub_type from [DATA-MODEL §4](DATA-MODEL.md#4-extracted-metadata-llm-per-document): topics, entities, people and doc mentions, key dates, a summary, plus decisions and action items for collaboration types and design docs.
   - Every item needs an evidence span. Items whose span doesn't contain the claimed value are dropped and counted in the report.
   - Long docs are extracted per section, and the results are merged.
5. **Resolve** names to canonical ids in the order given in [DATA-MODEL §4](DATA-MODEL.md#4-extracted-metadata-llm-per-document). Unresolved names become `provisional` nodes and are listed in the report.
6. **Link**: produce every link type in [DATA-MODEL §5](DATA-MODEL.md#5-document-to-document-links).
   - System links come from the metadata.
   - A resolved doc mention gets its link type from the (source type, target type) rule. This needs no LLM call.
   - Series and thread order are derived.
   - `SIMILAR_TO` links: top 3 per doc with cosine ≥ 0.85.
   - `WORKS_ON` (person → project) is derived once all docs are written.
7. **Write** Postgres ([DATA-MODEL §6](DATA-MODEL.md#6-postgres-storage-schema-docs-owned-by-ingestion)). This fills the denormalized `person_ids/topic_ids/entity_ids` arrays and `is_latest`, and writes all dates to `doc_dates`.
8. **Project** to Neo4j ([DATA-MODEL §7](DATA-MODEL.md#7-neo4j-graph-projection-of-6)) with `MERGE` and `UNWIND` batches of 1000. Constraints, range indexes and full-text indexes are created by a migration-like `graph-schema` step.

### Behavior
- **Idempotent:** if `content_hash` (sha256 of the file + its meta) is unchanged, skip the doc. `--force` re-processes. A changed doc is replaced per DATA-MODEL §10. A deleted source file removes the doc from PG and Neo4j (`--prune`).
- **Failures are isolated per doc.** Failed docs are logged with their reason and summarized at the end, and the run continues. Exit code 1 if any doc failed.
- **Concurrency:** parse/chunk run in a process pool. Embedding is batched. LLM extraction runs with bounded concurrency (4).
- **`graph-sync [--verify]`:** rebuilds or verifies the Neo4j projection from PG.
- **Report** (`IngestionReport`):
  - counts per status / sub_type
  - field coverage per sub_type (% of docs with each role/date/attribute filled)
  - provisional entities
  - dropped extractions (failed evidence check)
  - link counts per type
- **Upload path (stretch):** `ingest_upload(file, meta, owner_user_id, session_id) -> doc_id`. It runs the same pipeline. The doc is visible only to its owner within that session (no access items).

### Public API
`run_ingestion(source_dir, *, force, prune) -> IngestionReport`, `ingest_upload(...)`, `graph_sync(verify: bool)`, `IngestionReport`. Read-only access to the registries for retrieval: `get_person`, `get_entity`, `search_registry(name, type?)`.

## Success Criteria

- [ ] Parse + chunk + embed + index of the full corpus takes < 10 min on a laptop CPU. LLM extraction time depends on the provider (local Ollama on CPU is slower) and is reported separately, not gated.
- [ ] Extraction results are cached by `content_hash`, so re-ingesting unchanged docs or switching the embedding model never re-runs the LLM. A second run with no changes finishes in < 30 s and processes 0 docs.
- [ ] PG doc count equals the corpus count. Every doc has ≥ 1 chunk, ≥ 1 topic, an embedding of dim 384, `event_at`, and all **system** roles/attributes from its meta stored. Field coverage of system metadata is **100%** (test compares PG rows to the sidecars).
- [ ] **Link recall:** ≥ 95% of the system-derived links and ≥ 80% of the mention-derived links (`DISCUSSES`/`IMPLEMENTS`/`FOLLOWS_UP`) in `planted_links.yaml` exist in Neo4j. Link precision on the planted set is ≥ 0.8.
- [ ] **Resolution:** ≥ 90% of alias mentions in the extraction ground truth resolve to the right canonical id. Provisional entities make up ≤ 5% of all entities.
- [ ] Every planted cross-category fact's docs are connected within 2 hops in the graph (traversal respects the supernode guard).
- [ ] `graph-sync --verify` exits 0 after a full run and after an incremental re-ingest of 5 changed docs.
- [ ] A corrupted PDF in the fixture corpus is reported as failed and does not abort the run.
- [ ] Integration test on a 10-doc fixture (fake LLM + fake embedder) asserts exact PG rows and graph nodes/edges for one doc of each kind (email, meeting, contract, PR).

## Boundaries (module-specific)

- Ask first: changing chunk size/overlap, the embedding model or the extraction schema (requires re-ingestion and an eval re-baseline). Changing the link-type rules.
- Never: ingest a doc without `access_item_ids` (except session uploads with an owner). Never store an extracted item without an evidence span. Never let Neo4j hold data that isn't derivable from PG.
