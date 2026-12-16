"""Identity CLI.

python -m knowledge_assistant.identity seed --from data/seed
python -m knowledge_assistant.identity list-users

`seed` reads the demo password from the `SEED_USER_PASSWORD` environment variable. It is a
one-off CLI input rather than an application setting, so it is read here (the entry point) and
never stored, logged or passed anywhere but the hasher.
"""

import argparse
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from knowledge_assistant.identity.api import default_service, seed
from knowledge_assistant.identity.passwords import PasswordPolicyError
from knowledge_assistant.identity.seed_files import SeedError

SEED_CREDENTIAL_ENV = "SEED_USER_PASSWORD"


def main(argv: Sequence[str] | None = None, environ: Mapping[str, str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m knowledge_assistant.identity")
    commands = parser.add_subparsers(dest="command", required=True)
    seed_cmd = commands.add_parser("seed", help="upsert teams, users, access items and grants")
    seed_cmd.add_argument(
        "--from", dest="seed_root", type=Path, default=Path("data/seed"), help="seed directory"
    )
    commands.add_parser("list-users", help="print the user directory")
    args = parser.parse_args(argv)

    if args.command == "list-users":
        for user in default_service().list_users():
            print(f"{user.username}\t{user.display_name}\t{user.email}\t{user.team_id}")
        return 0

    env = os.environ if environ is None else environ
    password = env.get(SEED_CREDENTIAL_ENV)
    if not password:
        print(f"error: set {SEED_CREDENTIAL_ENV} to the demo user password", file=sys.stderr)
        return 2
    try:
        seed(args.seed_root, password=password)
    except (SeedError, PasswordPolicyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"identity: seeded from {args.seed_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
