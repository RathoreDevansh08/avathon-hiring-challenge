from typing import cast

from neo4j import Driver
from sqlalchemy import Engine

from knowledge_assistant.platform import FakeEmbedder, FakeLLM
from knowledge_assistant.platform.health import (
    CheckResult,
    default_checks,
    exit_code,
    render,
    run_checks,
)


def _ok() -> str:
    return "all good"


def _boom() -> str:
    raise ConnectionError("connection refused")


def test_successful_check_records_its_detail() -> None:
    results = run_checks([("postgres", _ok)])

    assert results == [CheckResult(name="postgres", ok=True, detail="all good")]


def test_failing_check_is_captured_and_later_checks_still_run() -> None:
    results = run_checks([("neo4j", _boom), ("postgres", _ok)])

    assert results[0] == CheckResult(
        name="neo4j", ok=False, detail="ConnectionError: connection refused"
    )
    assert results[1].ok is True


def test_exit_code_is_zero_only_when_every_check_passes() -> None:
    passing = [CheckResult("a", True, ""), CheckResult("b", True, "")]
    one_failing = [CheckResult("a", True, ""), CheckResult("b", False, "down")]

    assert exit_code(passing) == 0
    assert exit_code(one_failing) == 1


def test_render_shows_status_name_and_detail_per_row() -> None:
    table = render([CheckResult("postgres", True, "16.10"), CheckResult("neo4j", False, "down")])

    lines = table.splitlines()
    assert any("OK" in line and "postgres" in line and "16.10" in line for line in lines)
    assert any("FAIL" in line and "neo4j" in line and "down" in line for line in lines)


def test_default_checks_cover_every_service_in_order() -> None:
    names = [name for name, _ in default_checks()]

    assert names == ["postgres", "pgvector", "schemas", "neo4j", "embedder", "llm"]


def test_embedder_check_reports_model_and_dim() -> None:
    checks = dict(default_checks(embedder=FakeEmbedder(dim=384), embedding_dim=384))

    (result,) = run_checks([("embedder", checks["embedder"])])

    assert result.ok
    assert "fake" in result.detail
    assert "384" in result.detail


def test_embedder_check_fails_when_dim_differs_from_embedding_dim() -> None:
    checks = dict(default_checks(embedder=FakeEmbedder(dim=768), embedding_dim=384))

    (result,) = run_checks([("embedder", checks["embedder"])])

    assert not result.ok
    assert "768" in result.detail
    assert "EMBEDDING_DIM=384" in result.detail


def test_llm_check_can_be_skipped() -> None:
    names = [name for name, _ in default_checks(include_llm=False)]

    assert "llm" not in names


def test_llm_check_pings_the_fast_tier_and_reports_model_and_latency() -> None:
    llm = FakeLLM(default="OK")
    checks = dict(default_checks(llm=llm))

    (result,) = run_checks([("llm", checks["llm"])])

    assert result.ok
    assert "fake-model:fast" in result.detail
    assert "ms" in result.detail
    assert llm.calls[0].tier == "fast"


# --- database / graph checks against small in-memory stand-ins ---------------------------------


class _Result:
    def __init__(self, value: object) -> None:
        self._value = value

    def scalar_one(self) -> object:
        return self._value

    def scalar(self) -> object:
        return self._value

    def scalars(self) -> list[str]:
        assert isinstance(self._value, list)
        return self._value


class _Conn:
    def __init__(self, answers: dict[str, object]) -> None:
        self._answers = answers

    def __enter__(self) -> "_Conn":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def execute(self, statement: object) -> _Result:
        sql = str(statement)
        for needle, value in self._answers.items():
            if needle in sql:
                return _Result(value)
        raise AssertionError(f"unexpected SQL: {sql}")


class _Engine:
    def __init__(self, answers: dict[str, object]) -> None:
        self._answers = answers

    def connect(self) -> _Conn:
        return _Conn(self._answers)


class _ServerInfo:
    agent = "Neo4j/5.26.0"
    address = "localhost:7687"


class _Driver:
    def verify_connectivity(self) -> None:
        return None

    def get_server_info(self) -> _ServerInfo:
        return _ServerInfo()


def _db_results(answers: dict[str, object]) -> dict[str, CheckResult]:
    checks = default_checks(
        engine=cast(Engine, _Engine(answers)),
        driver=cast(Driver, _Driver()),
        include_llm=False,
        embedder=FakeEmbedder(dim=8),
        embedding_dim=8,
    )
    return {r.name: r for r in run_checks(checks)}


_ALL_SCHEMAS = ["identity", "docs", "telemetry", "sessions", "eval", "agent", "public"]


def test_healthy_database_and_graph_report_versions() -> None:
    results = _db_results(
        {"server_version": "16.4", "pg_extension": "0.8.0", "schemata": _ALL_SCHEMAS}
    )

    assert results["postgres"] == CheckResult("postgres", True, "PostgreSQL 16.4")
    assert results["pgvector"] == CheckResult("pgvector", True, "vector 0.8.0")
    assert results["schemas"].ok
    assert results["neo4j"].detail == "Neo4j Neo4j/5.26.0 at localhost:7687"
    assert results["embedder"].detail.startswith("fake dim=8")
    assert "llm" not in results


def test_missing_extension_and_schemas_fail_with_a_migration_hint() -> None:
    results = _db_results({"server_version": "16.4", "pg_extension": None, "schemata": ["docs"]})

    assert not results["pgvector"].ok
    assert "alembic upgrade head" in results["pgvector"].detail
    assert not results["schemas"].ok
    assert "missing schemas" in results["schemas"].detail


def test_embedding_dimension_mismatch_fails_the_embedder_row() -> None:
    checks = default_checks(
        engine=cast(Engine, _Engine({})),
        driver=cast(Driver, _Driver()),
        include_llm=False,
        embedder=FakeEmbedder(dim=4),
        embedding_dim=8,
    )

    results = {r.name: r for r in run_checks(checks)}

    assert not results["embedder"].ok
    assert "EMBEDDING_DIM=8" in results["embedder"].detail
