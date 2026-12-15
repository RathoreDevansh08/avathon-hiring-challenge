"""Golden-query runner, IR/RAG metrics and reports. See spec/SPEC-evaluation.md."""

from knowledge_assistant.evaluation.api import (
    GoldenQuery,
    QueryResult,
    RetrievalVariant,
    RunSummary,
    latest_run,
    load_suite,
    run_suite,
    write_report,
)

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
