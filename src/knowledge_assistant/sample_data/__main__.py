"""CLI: `python -m knowledge_assistant.sample_data validate|generate --root data`."""

import argparse
import sys
from pathlib import Path

from knowledge_assistant.platform import get_llm
from knowledge_assistant.sample_data.api import validate
from knowledge_assistant.sample_data.generation.build import generate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m knowledge_assistant.sample_data")
    sub = parser.add_subparsers(dest="command", required=True)
    val = sub.add_parser("validate", help="check the committed corpus (exit 1 on any problem)")
    val.add_argument("--root", type=Path, default=Path("data"))
    gen = sub.add_parser("generate", help="(re)build the corpus under <root>/raw (run once)")
    gen.add_argument("--root", type=Path, default=Path("data"))
    gen.add_argument("--no-llm", action="store_true", help="templated prose only (offline)")
    gen.add_argument(
        "--llm-interval", type=float, default=4.0, help="seconds between LLM calls (rate limits)"
    )
    args = parser.parse_args(argv)

    if args.command == "validate":
        report = validate(args.root)
        for sub_type, count in report.counts_by_sub_type.items():
            print(f"{sub_type:>16}: {count}")
        print(f"{sum(report.counts_by_sub_type.values()):>16}  documents")
        for error in report.errors:
            print(f"ERROR {error}")
        print("OK" if report.ok else f"FAILED: {len(report.errors)} problem(s)")
        return 0 if report.ok else 1

    llm = None if args.no_llm else get_llm
    result = generate(args.root, llm, llm_interval_s=args.llm_interval)
    print(f"generated {result.documents} documents under {args.root / 'raw'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
