"""Markdown + CSV report for a run (SPEC-evaluation → Runner and storage).

Rendering is pure (`render_markdown`, `metric_rows`, `query_rows`); `write_report` does the I/O.
Sections: provenance, pass/fail vs targets, variant table, per-category breakdown, worst 5
queries with trace ids, and the delta vs the previous run (flagged if the judge changed).
"""

import csv
from collections.abc import Sequence
from pathlib import Path

from knowledge_assistant.evaluation import metrics as m
from knowledge_assistant.evaluation.models import QueryResult, RunSummary
from knowledge_assistant.evaluation.targets import NOT_MEASURED_HERE, TARGETS, target_variant

WORST_N = 5
METRIC_ORDER: tuple[str, ...] = (
    "queries",
    "precision@5",
    "precision@10",
    "recall@5",
    "recall@10",
    "mrr",
    "ndcg@10",
    "citation_precision",
    "key_fact_recall",
    "faithfulness",
    "answer_relevance",
    "refusal_accuracy",
    "false_refusal_rate",
    "acl_violations",
    "filter_extraction_f1",
    "latency_p50_ms",
    "latency_p95_ms",
    "retrieval_error",
    "agent_error",
    "judge_error",
)
CATEGORY_METRICS: tuple[str, ...] = (
    "precision@5",
    "recall@10",
    "mrr",
    "ndcg@10",
    "key_fact_recall",
    "faithfulness",
)
QUALITY_METRICS: tuple[str, ...] = (
    "recall@10",
    "mrr",
    "key_fact_recall",
    "faithfulness",
    "citation_precision",
)


def query_category(query_id: str) -> str:
    """Category code from a golden id, e.g. GQ-ENT-04 → ENT; ids without one → OTHER."""
    parts = query_id.split("-")
    return parts[1].upper() if len(parts) >= 3 and parts[1] else "OTHER"


def ordered_metrics(names: set[str]) -> list[str]:
    known = [name for name in METRIC_ORDER if name in names]
    return known + sorted(names - set(known))


def _fmt(value: float | None) -> str:
    if value is None:
        return "–"
    return f"{value:.0f}" if abs(value) >= 100 or value == int(value) else f"{value:.3f}"


def quality_score(result: QueryResult) -> float | None:
    """Mean of the available quality metrics; 0 for a failed or falsely refused query."""
    if result.metrics.get("agent_error") or result.metrics.get("false_refusal_rate"):
        return 0.0
    return m.mean_defined(result.metrics.get(name) for name in QUALITY_METRICS)


def worst_queries(results: Sequence[QueryResult], n: int = WORST_N) -> list[QueryResult]:
    scored = [(score, r) for r in results if (score := quality_score(r)) is not None]
    scored.sort(key=lambda item: (item[0], item[1].query_id))
    return [result for _, result in scored[:n]]


def category_breakdown(results: Sequence[QueryResult]) -> dict[str, dict[str, float | None]]:
    groups: dict[str, list[QueryResult]] = {}
    for result in results:
        groups.setdefault(query_category(result.query_id), []).append(result)
    return {
        category: {
            name: m.mean_defined(r.metrics.get(name) for r in rows) for name in CATEGORY_METRICS
        }
        | {"queries": float(len(rows))}
        for category, rows in sorted(groups.items())
    }


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def render_markdown(run: RunSummary, previous: RunSummary | None = None) -> str:
    variants = list(run.metrics)
    target = target_variant(variants) if variants else None
    target_metrics = run.metrics.get(target, {}) if target else {}
    target_rows = [r for r in run.results if r.variant == target]

    lines = [
        f"# Evaluation report — run `{run.run_id}`",
        "",
        f"- Date: {run.started_on.isoformat()}",
        f"- Git sha: `{run.git_sha}`",
        f"- Corpus hash: `{run.corpus_hash}`",
        f"- Judge: `{run.judge_model}` (prompt `{run.judge_prompt_version}`)",
        f"- Variants: {', '.join(variants) or 'none'}; targets checked on `{target}`",
        f"- Queries: {len({r.query_id for r in run.results})}",
        "",
        "## Targets",
        "",
    ]
    lines += _table(
        ["Metric", "Target", "Value", "Result"],
        [
            [
                t.metric,
                t.describe(),
                _fmt(target_metrics.get(t.metric)),
                "PASS" if run.targets_met.get(t.metric) else "FAIL",
            ]
            for t in TARGETS
        ],
    )
    lines += ["", "Not measured by the evaluation module (lighter scope): "]
    lines += [f"- {item}" for item in NOT_MEASURED_HERE]

    lines += ["", "## Retrieval variants", ""]
    names = ordered_metrics({name for values in run.metrics.values() for name in values})
    lines += _table(
        ["Metric", *variants],
        [[name, *(_fmt(run.metrics[v].get(name)) for v in variants)] for name in names],
    )

    lines += ["", f"## Per-category breakdown (`{target}`)", ""]
    breakdown = category_breakdown(target_rows)
    lines += _table(
        ["Category", "queries", *CATEGORY_METRICS],
        [
            [cat, _fmt(values["queries"]), *(_fmt(values[name]) for name in CATEGORY_METRICS)]
            for cat, values in breakdown.items()
        ],
    )

    lines += ["", f"## Worst {WORST_N} queries (`{target}`)", ""]
    lines += _table(
        ["Query", "Score", "Refused", "Trace id"],
        [
            [
                r.query_id,
                _fmt(quality_score(r)),
                "yes" if r.refused else "no",
                f"`{r.trace_id}`" if r.trace_id else "–",
            ]
            for r in worst_queries(target_rows)
        ],
    )

    lines += ["", "## Delta vs previous run", ""]
    lines += _delta_section(run, previous, target)
    return "\n".join(lines) + "\n"


def _delta_section(run: RunSummary, previous: RunSummary | None, target: str | None) -> list[str]:
    if previous is None or target is None:
        return ["No previous run."]
    lines = [f"Previous run `{previous.run_id}` ({previous.started_on.isoformat()})."]
    judge_now = (run.judge_model, run.judge_prompt_version)
    judge_then = (previous.judge_model, previous.judge_prompt_version)
    if judge_now != judge_then:
        lines.append(
            f"**Judge changed** ({judge_then[0]} / {judge_then[1]} → "
            f"{judge_now[0]} / {judge_now[1]}): judge-scored metrics are not comparable."
        )
    if previous.corpus_hash != run.corpus_hash:
        lines.append("**Corpus changed** since the previous run.")
    now = run.metrics.get(target, {})
    then = previous.metrics.get(target, {})
    rows = []
    for name in ordered_metrics(set(now) | set(then)):
        current, before = now.get(name), then.get(name)
        delta = current - before if current is not None and before is not None else None
        rows.append([name, _fmt(before), _fmt(current), _fmt_delta(delta)])
    lines.append("")
    lines += _table(["Metric", "Previous", "Current", "Δ"], rows)
    return lines


def _fmt_delta(delta: float | None) -> str:
    return "–" if delta is None else f"{delta:+.3f}"


def metric_rows(run: RunSummary) -> list[list[str]]:
    rows = [["run_id", "variant", "metric", "value"]]
    for variant, values in run.metrics.items():
        rows += [[str(run.run_id), variant, name, repr(values[name])] for name in sorted(values)]
    return rows


def query_rows(run: RunSummary) -> list[list[str]]:
    names = sorted({name for r in run.results for name in r.metrics})
    rows = [["query_id", "category", "variant", "refused", "trace_id", "retrieved", *names]]
    for r in run.results:
        rows.append(
            [
                r.query_id,
                query_category(r.query_id),
                r.variant,
                str(r.refused).lower(),
                str(r.trace_id or ""),
                " ".join(r.retrieved_doc_ids),
                *(repr(r.metrics[name]) if name in r.metrics else "" for name in names),
            ]
        )
    return rows


def _write_csv(path: Path, rows: Sequence[Sequence[str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows(rows)


def write_report(run: RunSummary, out_dir: Path, *, previous: RunSummary | None = None) -> Path:
    """Write `eval-<run_id>.md`, `eval-<run_id>-metrics.csv` and `-queries.csv`; return the .md."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"eval-{run.run_id}"
    markdown = out_dir / f"{stem}.md"
    markdown.write_text(render_markdown(run, previous), encoding="utf-8")
    _write_csv(out_dir / f"{stem}-metrics.csv", metric_rows(run))
    _write_csv(out_dir / f"{stem}-queries.csv", query_rows(run))
    return markdown
