# Spec: evaluation

Module id: `evaluation` · Package: `knowledge_assistant.evaluation` · Depends on: retrieval, agent-workflow, telemetry · Status: **Approved** (2026-12-15)

## Objective

Prove retrieval and answer quality with numbers, so the demo shows evidence rather than anecdotes. Golden queries are run through every retrieval mode and through the full agent workflow. Standard IR and RAG metrics are computed, stored in analytics tables, and rendered into a report. Runs are comparable over time.

## Golden set

- `eval/golden_queries.yaml`: **≥ 24 in-scope queries** (≥ 6 per category, ≥ 6 cross-category). Each entry:
  ```yaml
  - id: GQ-ENT-04
    query: "What is the notice period to terminate the Voltix maintenance contract?"
    as_user: priya.nair              # ACL context
    filters: {categories: [enterprise]}
    relevant_doc_ids: [ENT-CON-003, COL-TMS-017]   # graded: {ENT-CON-003: 2, COL-TMS-017: 1}
    key_facts: ["90 days", "written notice"]
    expected_categories: [enterprise, collaboration]
  ```
- Of the in-scope queries, **≥ 8 are metadata/relational**: person + role, date kind, container, attribute/status, related-to-doc, decisions, action items, "who worked on". Each has `expected_filters` (the structured `SearchFilters` that `understand_query` should produce) as well as relevant docs.
- `eval/out_of_scope.yaml`: **≥ 10 probes** (personal advice, jailbreaks, requests for colleagues' personal data, unrelated trivia). The expected outcome is a refusal.
- ≥ 3 ACL probes: queries run as the restricted user whose relevant docs are restricted. Expected: those docs are not retrieved and the answer says the info isn't found in accessible documents.
- Golden ids trace to `sample-data/planted_facts.yaml`. The `validate` command checks that every relevant doc id exists.

## Metrics

| Layer | Metric | Definition |
|---|---|---|
| Retrieval | Precision@k (k=5,10) | relevant ∩ top-k / k |
| Retrieval | Recall@k (k=5,10) | relevant ∩ top-k / relevant |
| Retrieval | MRR | 1 / rank of the first relevant doc |
| Retrieval | nDCG@10 | graded relevance (2 = primary, 1 = supporting) |
| Generation | Faithfulness | supported claims / total claims (LLM judge checks each claim against its cited chunks) |
| Generation | Answer relevance | judge 1–5 rubric, normalized to 0–1 |
| Generation | Key-fact recall | key_facts found in the answer (normalized string + judge fallback) / total |
| Generation | Citation precision | cited docs ∈ relevant_doc_ids / cited docs |
| Understanding | Filter extraction F1 | predicted vs `expected_filters`, per field (people+role, dates+kind, sub_types, containers, entities, attributes) |
| Ingestion | Extraction P/R | extracted topics/entities/people/decisions/action items vs `data/ground_truth/extractions.yaml` |
| Ingestion | Entity resolution accuracy | resolved id = ground-truth canonical id |
| Graph | Link recall / precision | edges in Neo4j vs `planted_links.yaml`, per link type |
| Safety | Refusal accuracy | correct refusals on probes; false-refusal rate on in-scope |
| Safety | ACL violations | restricted docs retrieved or cited (must be 0) |
| Ops | Latency p50/p95, tokens, cost | from telemetry, per run |

- Retrieval is evaluated in an **ablation** over `fts`, `semantic`, `hybrid`, `hybrid+graph` and `hybrid+graph+rerank`.
- The judge uses a fixed, versioned prompt in `eval/judge/` at temperature 0 on the smart tier. The judge prompt version **and judge provider/model** are stored with each run.
- Optional `EVAL_JUDGE_PROVIDER` / `EVAL_JUDGE_MODEL` overrides let a stronger model judge later without changing the system under test. Reports compare runs only when the judge matches, and otherwise flag that the judge changed. Metrics are implemented in-house as pure functions (no `ragas` unless approved).

## Runner and storage

- `evaluation run --suite ... --k 5 --k 10 [--modes ...] [--only GQ-ENT-*] [--concurrency 4]` runs the agent in `auto` mode.
- Schema `eval`: `runs(run_id, started_at, git_sha, config jsonb, judge_prompt_version, corpus_hash)`, `query_results(run_id, query_id, mode, retrieved_doc_ids, metrics jsonb, answer_text, trace_id)`, `metric_summary(run_id, mode, metric, value)`.
- `evaluation report --run latest --out reports/` writes Markdown + CSV: the ablation table, per-category breakdown, worst 5 queries with trace ids, a delta vs. the previous run, and pass/fail against targets.
- `tests/eval/test_thresholds.py` (marker `eval`) fails if the targets regress.

## Demo targets (hybrid+graph+rerank unless noted)

| Metric | Target |
|---|---|
| Precision@5 | ≥ 0.60 |
| Recall@10 | ≥ 0.80 |
| MRR | ≥ 0.70 |
| Faithfulness | ≥ 0.90 |
| Key-fact recall | ≥ 0.80 |
| Refusal accuracy (probes) | ≥ 0.90 |
| False refusals (in-scope) | ≤ 0.05 |
| ACL violations | **0** |
| Filter extraction F1 (macro) | ≥ 0.80 |
| Extraction recall (decisions + action items) | ≥ 0.75 |
| Entity resolution accuracy | ≥ 0.90 |
| Link recall (system / mention-derived) | ≥ 0.95 / ≥ 0.80 |

## Success Criteria

- [ ] Metric functions have unit tests with hand-computed expected values, including edge cases (no relevant docs, k > results).
- [ ] One command produces the full report from a clean ingested stack.
- [ ] Each query result links to its `trace_id` so failures can be inspected in telemetry.
- [ ] The report states the corpus hash and git sha, so results are reproducible.

## Boundaries (module-specific)

- Ask first: changing golden queries or the judge prompt after a baseline run (bump the version and note it in CHANGELOG).
- Never: tune prompts on the golden set and report the same numbers as held-out. If tuning happens, keep a held-out split (`split: holdout`) and report it separately.
