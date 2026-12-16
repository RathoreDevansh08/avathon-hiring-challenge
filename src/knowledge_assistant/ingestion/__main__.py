"""CLI: `python -m knowledge_assistant.ingestion <command>`.

run --source data/raw [--force] [--prune]   build vector / FTS / graph indexes
graph-sync [--verify]                        rebuild (or verify) the Neo4j projection
graph-schema                                 create Neo4j constraints and indexes
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from knowledge_assistant.ingestion.api import graph_sync, run_ingestion
from knowledge_assistant.ingestion.graph_store import GraphStore
from knowledge_assistant.platform import get_neo4j_driver
from knowledge_assistant.telemetry import configure_logging, flush


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m knowledge_assistant.ingestion")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="ingest a corpus directory")
    run.add_argument("--source", type=Path, default=Path("data/raw"))
    run.add_argument("--force", action="store_true", help="re-process unchanged documents")
    run.add_argument("--prune", action="store_true", help="remove docs whose source is gone")

    sync = commands.add_parser("graph-sync", help="rebuild or verify the Neo4j projection")
    sync.add_argument("--verify", action="store_true", help="compare only; exit 1 on drift")

    commands.add_parser("graph-schema", help="create Neo4j constraints and indexes")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    configure_logging()
    try:
        if args.command == "run":
            report = run_ingestion(args.source, force=args.force, prune=args.prune)
            print(report.model_dump_json(indent=2))
            return 0 if report.ok else 1
        if args.command == "graph-sync":
            sync_report = graph_sync(verify=args.verify)
            print(sync_report.model_dump_json(indent=2))
            return 0 if sync_report.ok else 1
        GraphStore(get_neo4j_driver()).ensure_schema()
        print("graph schema ok")
        return 0
    finally:
        flush()


if __name__ == "__main__":
    sys.exit(main())
