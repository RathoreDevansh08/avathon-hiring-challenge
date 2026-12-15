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
