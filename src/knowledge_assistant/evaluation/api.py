"""Public API of the evaluation module (spec/SPEC-evaluation.md).

Scope (user decision 2026-12-15, "lighter evaluation"): >= 20 in-scope + >= 10 out-of-scope +
>= 3 ACL probes; retrieval ablation limited to `hybrid` vs `hybrid+graph`.

The functions here use the process-wide engine / LLM. For injected collaborators use
`runner.execute_suite` with `EvalDependencies` (tests) or `wiring.default_dependencies`.
"""

from pathlib import Path

from knowledge_assistant.evaluation import report, runner, wiring
from knowledge_assistant.evaluation import suite as suite_loader
from knowledge_assistant.evaluation.models import (
    GoldenQuery,
    QueryResult,
    RetrievalVariant,
    RunSummary,
)
from knowledge_assistant.evaluation.repository import EvalRepository
from knowledge_assistant.platform import get_engine

__all__ = [
    "GoldenQuery",
    "QueryResult",
    "RetrievalVariant",
    "RunSummary",
    "latest_run",
    "load_suite",
    "run_suite",
    "write_report",
]


def load_suite(path: Path) -> list[GoldenQuery]:
    return suite_loader.load_suite(path)


def run_suite(
    suite: list[GoldenQuery],
    *,
    ks: tuple[int, ...] = (5, 10),
    variants: tuple[RetrievalVariant, ...] = ("hybrid", "hybrid+graph"),
    concurrency: int = 4,
) -> RunSummary:
    deps = wiring.default_dependencies(judge=wiring.build_judge())
    return runner.execute_suite(suite, deps, ks=ks, variants=variants, concurrency=concurrency)


def write_report(run: RunSummary, out_dir: Path, *, previous: RunSummary | None = None) -> Path:
    """Markdown + CSV report; returns the Markdown path."""
    return report.write_report(run, out_dir, previous=previous)


def latest_run() -> RunSummary | None:
    return EvalRepository(get_engine()).load_latest()
