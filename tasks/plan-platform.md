# Plan: platform (module 1)

Spec: [SPEC-platform.md](../spec/SPEC-platform.md) · Tasks: T1.0–T1.12 in [todo.md](todo.md) · Status: **Approved** (2026-12-15)

## Dependency graph (inside the module)

```
T1.0 commit specs (+ first push, creds)
  └─ T1.1 project skeleton + settings + quality gate
       └─ T1.2 pre-commit + import-linter contracts
            ├─ T1.3 compose: postgres + neo4j
            │    └─ T1.4 DB factory + Alembic baseline
            │         └─ T1.5 health check CLI (PG + Neo4j)  ◀── Checkpoint P1
            │              ├─ T1.6 LLMClient interface + FakeLLM + registry + contract suite
            │              │    └─ T1.7 retry + timeout policy
            │              │         └─ T1.8 Ollama provider + compose service + pull-models + check  ◀── Checkpoint P2
            │              ├─ T1.9 Embedder (fake + sentence-transformers) + check
            │              └─ T1.10 Reranker (fake + cross-encoder)
            └─────────────── T1.11 Dockerfile + app service (needs T1.5, T1.8)
                                 └─ T1.12 CI workflow + swap drill  ◀── Checkpoint P3 (platform done)
```

## Slicing approach

Platform is infrastructure, so each slice ends in something you can **run and observe**, not just code that compiles:
- T1.1: `uv run pytest` and `get_settings()` work.
- T1.5: `platform check` reports PG + Neo4j.
- T1.8: `platform check` also pings a real local LLM. The contract suite runs against it.
- T1.9/10: `check` loads the embedder.
- T1.11: `docker compose up --build` serves a page.
- T1.12: CI is green.

The health check grows with every slice, so it's the running proof.

High-risk work comes early: the Ollama provider (T1.8) lands before the embedding/reranker work, so model-speed problems surface at Checkpoint P2 while defaults are still cheap to change.

## Package layout produced by this plan

```
src/knowledge_assistant/platform/
├── __init__.py            # re-exports public API
├── api.py                 # get_settings, get_engine, session_scope, get_neo4j_driver, get_llm, get_embedder, get_reranker
├── settings.py
├── db.py
├── graph.py
├── health.py
├── __main__.py            # `check`, `pull-models`
├── llm/
│   ├── base.py            # LLMClient protocol, Message, LLMResult, Usage, errors
│   ├── retry.py
│   ├── fake.py
│   └── providers/{__init__.py, ollama.py}
└── models/
    ├── embedder.py        # Embedder protocol, SentenceTransformerEmbedder, FakeEmbedder
    └── reranker.py        # Reranker protocol, CrossEncoderReranker, FakeReranker
```

## Spec amendments to apply in T1.0 (if you approve)

1. SPEC-platform "init SQL" → "Alembic revision `0001_platform_baseline`" (works in CI too).
2. `scripts/pull-models.sh` → `python -m knowledge_assistant.platform pull-models`.
3. `DATABASE_URL` default uses host port 5433.

## T1.8 benchmark (2026-12-15)

Ollama 0.13.5 in Docker Desktop (8 GB VM), CPU only (host GPU: MX550 2 GB, unused). Structured
output (`Causes` schema, 5 items, ~250 output tokens), temperature 0, 10 runs per tier,
`OLLAMA_MAX_LOADED_MODELS=1`.

| Tier | Model | Valid | p50 | p95 | Throughput |
|---|---|---|---|---|---|
| fast | llama3.2:3b | 10/10 | 44.3 s | 53.3 s | ~6 tok/s |
| smart | qwen2.5:7b-instruct | 9/10 | 66.0 s | 79.6 s | ~3 tok/s |

- The single smart failure was `LLMTimeout` at 120 s on the first run (cold load + tier swap), not
  invalid JSON: 9/9 completed replies were valid.
- Contract suite against Ollama: 5/5 passed (2 min 51 s). `platform check` LLM ping: ~1 s.
- **Both tiers exceed the 30 s p50 threshold** → model-default decision raised at Checkpoint P2.

## T1.8b hosted provider check (2026-12-15)

Groq via `openai_compatible`, models available to the key: `openai/gpt-oss-120b`, `openai/gpt-oss-20b`,
`qwen/qwen3.8-27b` (the earlier Llama defaults were not offered).

| Model | Short reply | Structured (`max_tokens=50`) | Structured (`max_tokens=300`) |
|---|---|---|---|
| `qwen/qwen3.8-27b` | ~110–250 ms | 5/5 | 5/5 |
| `openai/gpt-oss-120b` | ~800 ms | 0/5 (hidden reasoning exhausts the budget; Groq rejects truncated JSON) | 5/5 |

Decision (user, Checkpoint P2): `qwen/qwen3.8-27b` for both tiers. Contract suite vs Groq: 5/5 in 3 s
(Ollama on CPU: 2 min 51 s). `platform check` LLM ping: ~260 ms.
