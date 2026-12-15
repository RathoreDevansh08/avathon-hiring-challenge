"""Platform CLI.

python -m knowledge_assistant.platform check [--no-llm]
python -m knowledge_assistant.platform pull-models
"""

import argparse
import sys
from collections.abc import Sequence

from knowledge_assistant.platform.health import default_checks, exit_code, render, run_checks
from knowledge_assistant.platform.llm.providers.ollama import pull_models
from knowledge_assistant.platform.settings import get_settings


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m knowledge_assistant.platform")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="check that every backing service is ready")
    check.add_argument("--no-llm", action="store_true", help="skip the LLM ping")
    commands.add_parser("pull-models", help="pull the smart/fast tier models into Ollama")
    args = parser.parse_args(argv)

    if args.command == "pull-models":
        pull_models(get_settings())
        return 0

    results = run_checks(default_checks(include_llm=not args.no_llm))
    print(render(results))
    return exit_code(results)


if __name__ == "__main__":
    sys.exit(main())
