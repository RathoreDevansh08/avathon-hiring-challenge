"""Platform CLI: `python -m knowledge_assistant.platform check`."""

import argparse
import sys
from collections.abc import Sequence

from knowledge_assistant.platform.health import default_checks, exit_code, render, run_checks


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m knowledge_assistant.platform")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="check that every backing service is reachable and ready")
    parser.parse_args(argv)

    results = run_checks(default_checks())
    print(render(results))
    return exit_code(results)


if __name__ == "__main__":
    sys.exit(main())
