"""Health checks for the stack. Each check returns a detail string or raises."""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from neo4j import Driver
from sqlalchemy import Engine, text

from knowledge_assistant.platform.db import get_engine
from knowledge_assistant.platform.graph import get_neo4j_driver
from knowledge_assistant.platform.llm import LLMClient, Message, get_llm
from knowledge_assistant.platform.models import Embedder, get_embedder
from knowledge_assistant.platform.settings import get_settings

Check = Callable[[], str]

# Must match migrations/versions/0001_platform_baseline.py.
EXPECTED_SCHEMAS = frozenset({"identity", "docs", "telemetry", "sessions", "eval", "agent"})


@dataclass(frozen=True)
class CheckResult:
    name: str
    ok: bool
    detail: str


def run_checks(checks: Sequence[tuple[str, Check]]) -> list[CheckResult]:
    """Run every check; a failure is recorded and never stops the remaining checks."""
    results = []
    for name, check in checks:
        try:
            results.append(CheckResult(name, True, check()))
        except Exception as exc:
            results.append(CheckResult(name, False, f"{type(exc).__name__}: {exc}"))
    return results


def exit_code(results: Sequence[CheckResult]) -> int:
    return 0 if all(result.ok for result in results) else 1


def render(results: Sequence[CheckResult]) -> str:
    width = max((len(result.name) for result in results), default=0)
    return "\n".join(
        f"{'OK  ' if result.ok else 'FAIL'}  {result.name.ljust(width)}  {result.detail}"
        for result in results
    )


def default_checks(
    *,
    engine: Engine | None = None,
    driver: Driver | None = None,
    llm: LLMClient | None = None,
    include_llm: bool = True,
    embedder: Embedder | None = None,
    embedding_dim: int | None = None,
) -> list[tuple[str, Check]]:
    """Checks for Postgres, pgvector, module schemas, Neo4j and (optionally) the LLM.

    Clients resolve lazily, so a misconfigured service fails only its own row.
    """

    def postgres() -> str:
        with (engine or get_engine()).connect() as conn:
            version = conn.execute(text("SHOW server_version")).scalar_one()
        return f"PostgreSQL {version}"

    def pgvector() -> str:
        with (engine or get_engine()).connect() as conn:
            version = conn.execute(
                text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            ).scalar()
        if version is None:
            raise RuntimeError("extension 'vector' not installed; run `alembic upgrade head`")
        return f"vector {version}"

    def schemas() -> str:
        with (engine or get_engine()).connect() as conn:
            present = set(
                conn.execute(text("SELECT schema_name FROM information_schema.schemata")).scalars()
            )
        missing = EXPECTED_SCHEMAS - present
        if missing:
            raise RuntimeError(f"missing schemas {sorted(missing)}; run `alembic upgrade head`")
        return ", ".join(sorted(EXPECTED_SCHEMAS))

    def neo4j() -> str:
        graph = driver or get_neo4j_driver()
        graph.verify_connectivity()
        info = graph.get_server_info()
        return f"Neo4j {info.agent} at {info.address}"

    def embedder_check() -> str:
        model = embedder or get_embedder()
        expected = embedding_dim or get_settings().embedding_dim
        started = time.perf_counter()
        (vector,) = model.embed(["health check"], kind="query")
        elapsed_ms = (time.perf_counter() - started) * 1000
        if len(vector) != expected:
            raise RuntimeError(
                f"{model.name} returned {len(vector)} dims but EMBEDDING_DIM={expected}"
            )
        return f"{model.name} dim={len(vector)} ({elapsed_ms:.0f} ms incl. first load)"

    def llm_ping() -> str:
        result = (llm or get_llm()).complete(
            [Message(role="user", content="Reply with the single word OK.")],
            tier="fast",
            temperature=0,
            max_tokens=5,
        )
        return f"{result.model} replied in {result.latency_ms:.0f} ms"

    checks: list[tuple[str, Check]] = [
        ("postgres", postgres),
        ("pgvector", pgvector),
        ("schemas", schemas),
        ("neo4j", neo4j),
        ("embedder", embedder_check),
    ]
    if include_llm:
        checks.append(("llm", llm_ping))
    return checks
