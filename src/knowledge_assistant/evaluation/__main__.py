"""Evaluation CLI.

    python -m knowledge_assistant.evaluation run [--suite FILE ...] [--k 5 --k 10]
        [--variants hybrid hybrid+graph] [--only GQ-ENT-*] [--concurrency 4]
        [--judge-provider P] [--judge-model M] [--no-judge] [--report-out reports/]
    python -m knowledge_assistant.evaluation report [--run latest|<run-id>] [--out reports/]

Judge override: `--judge-provider/--judge-model`, else the `EVAL_JUDGE_PROVIDER` /
`EVAL_JUDGE_MODEL` environment variables. They are read only here (the CLI entry), so the
system under test keeps using the configured provider while a different model judges.
"""

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast
from uuid import UUID

from knowledge_assistant import telemetry
from knowledge_assistant.evaluation import api
from knowledge_assistant.evaluation.judge import Judge
from knowledge_assistant.evaluation.models import RetrievalVariant, RunSummary
from knowledge_assistant.evaluation.repository import EvalRepository
from knowledge_assistant.evaluation.runner import execute_suite
from knowledge_assistant.evaluation.suite import merge_suites, select_queries
from knowledge_assistant.evaluation.targets import TARGETS, target_variant
from knowledge_assistant.evaluation.wiring import build_judge, default_dependencies
from knowledge_assistant.platform import get_engine, get_settings
from knowledge_assistant.platform.llm import create_llm

DEFAULT_SUITES = (Path("eval/golden_queries.yaml"), Path("eval/out_of_scope.yaml"))
VARIANTS: tuple[RetrievalVariant, ...] = ("hybrid", "hybrid+graph")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m knowledge_assistant.evaluation")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run the golden-query suite and store the results")
    run.add_argument("--suite", type=Path, action="append", dest="suites")
    run.add_argument("--k", type=int, action="append", dest="ks")
    run.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    run.add_argument("--only", action="append", default=[], help="query id glob, repeatable")
    run.add_argument("--concurrency", type=int, default=4)
    run.add_argument("--judge-provider")
    run.add_argument("--judge-model")
    run.add_argument("--no-judge", action="store_true", help="skip LLM-judged metrics")
    run.add_argument("--report-out", type=Path, help="also write the report here")

    report = commands.add_parser("report", help="write the Markdown + CSV report for a run")
    report.add_argument("--run", default="latest", help="'latest' or a run id")
    report.add_argument("--out", type=Path, default=Path("reports"))
    return parser


def _judge(args: argparse.Namespace) -> Judge | None:
    if args.no_judge:
        return None
    provider = args.judge_provider or os.environ.get("EVAL_JUDGE_PROVIDER")
    model = args.judge_model or os.environ.get("EVAL_JUDGE_MODEL")
    if not provider and not model:
        return build_judge()
    settings = get_settings()
    update: dict[str, str] = {}
    if provider:
        update["llm_provider"] = provider
    if model:
        update["llm_model_smart"] = model
        update["ollama_model_smart"] = model
    judge_settings = settings.model_copy(update=update)
    label = f"{judge_settings.llm_provider}:{model or 'default'}"
    return build_judge(create_llm(judge_settings), model_label=label)


def _print_summary(run: RunSummary) -> None:
    variant = target_variant(list(run.metrics)) if run.metrics else None
    print(f"run {run.run_id}  git {run.git_sha[:12]}  corpus {run.corpus_hash}")
    if variant is None:
        return
    values = run.metrics[variant]
    for target in TARGETS:
        value = values.get(target.metric)
        shown = "n/a" if value is None else f"{value:.3f}"
        status = "PASS" if run.targets_met.get(target.metric) else "FAIL"
        print(f"  {target.metric:<22} {shown:>7}  {target.describe():<8} {status}")


def _run(args: argparse.Namespace) -> int:
    suite_paths: list[Path] = args.suites or [p for p in DEFAULT_SUITES if p.is_file()]
    if not suite_paths:
        print("no suite files found; pass --suite", file=sys.stderr)
        return 2
    queries = select_queries(merge_suites([api.load_suite(p) for p in suite_paths]), args.only)
    if not queries:
        print("no queries selected", file=sys.stderr)
        return 2
    ks = tuple(sorted(set(args.ks or [5, 10])))
    variants = cast(tuple[RetrievalVariant, ...], tuple(args.variants))
    deps = default_dependencies(judge=_judge(args))
    config = {"suites": [p.as_posix() for p in suite_paths], "only": args.only}
    run = execute_suite(
        queries, deps, ks=ks, variants=variants, concurrency=args.concurrency, config=config
    )
    _print_summary(run)
    if args.report_out is not None:
        previous = EvalRepository(get_engine()).load_previous(run.run_id)
        print(api.write_report(run, args.report_out, previous=previous))
    return 0


def _report(args: argparse.Namespace) -> int:
    repository = EvalRepository(get_engine())
    run = repository.load_latest() if args.run == "latest" else repository.load_run(UUID(args.run))
    if run is None:
        print(f"run {args.run} not found", file=sys.stderr)
        return 1
    previous = repository.load_previous(run.run_id)
    print(api.write_report(run, args.out, previous=previous))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    telemetry.configure_logging(get_settings().log_level)
    try:
        return _run(args) if args.command == "run" else _report(args)
    finally:
        telemetry.flush()


if __name__ == "__main__":
    sys.exit(main())
