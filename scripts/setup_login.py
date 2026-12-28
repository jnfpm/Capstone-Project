"""Generate private credentials. Existing accounts only change with --reset."""

import argparse
import secrets
from pathlib import Path

from dotenv import dotenv_values, set_key

from aml.app.credentials import ACCOUNTS, hash_key, password_hash

ENV = Path(__file__).resolve().parents[1] / ".env"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reset", choices=ACCOUNTS, help="Replace only this account's password")
    args = parser.parse_args()
    saved = dotenv_values(ENV)
    for username in [args.reset] if args.reset else ACCOUNTS:
        key = hash_key(username)
        if saved.get(key) and not args.reset:
            continue
        password = secrets.token_urlsafe(18)
        set_key(str(ENV), key, password_hash(password), quote_mode="never")
        # Show the password once in the operator's terminal. Only its hash goes in .env.
        print(f"{username}  {password}")


if __name__ == "__main__":
    main()
