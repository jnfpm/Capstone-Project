"""Manage CLEAR accounts with python -m scripts.manage_users. Run outside the app."""

import argparse
from getpass import getpass

from pymongo import MongoClient
from pymongo.errors import DuplicateKeyError, PyMongoError

from agents import config
from aml.app.credentials import password_hash


def ensure_indexes(users):
    # MongoDB creates the collection on the first index. Disabled accounts keep both IDs.
    for field in ("username", "analyst_label"):
        users.create_index(field, unique=True)


def checked_hash(password: str) -> str:
    if not (
        len(password) >= 8
        and any(c.isalpha() for c in password)
        and any(c.isdigit() for c in password)
        and any(not c.isalnum() and not c.isspace() for c in password)
    ):
        raise ValueError("Use at least eight characters with a letter, a digit and a symbol.")
    return password_hash(password)


def create_user(users, username: str, name: str, label: str, password: str):
    if not username or username != username.lower() or any(c.isspace() for c in username):
        raise ValueError("Use a lowercase username without spaces.")
    if not name.strip() or not label.strip():
        raise ValueError("Name and analyst label are required.")
    # Insert only. An existing account must never be overwritten by a repeat setup.
    users.insert_one(
        {
            "username": username,
            "name": name.strip(),
            "analyst_label": label.strip(),
            "password_hash": checked_hash(password),
            "is_active": True,
        }
    )


def update_user(users, username: str, action: str, value: str = ""):
    # Keep username and analyst_label immutable to preserve the decision history.
    if action == "rename" and value.strip():
        change = {"name": value.strip()}
    elif action == "reset":
        change = {"password_hash": checked_hash(value)}
    elif action in ("activate", "deactivate"):
        change = {"is_active": action == "activate"}
    else:
        raise ValueError("Invalid action or empty name.")
    result = users.update_one({"username": username}, {"$set": change})
    if not result.matched_count:
        raise ValueError("Unknown username.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("create", "rename", "reset", "activate", "deactivate"):
        command = commands.add_parser(action)
        command.add_argument("username")
        if action in ("create", "rename"):
            command.add_argument("--name", required=True)
        if action == "create":
            command.add_argument("--label", required=True)
    args = parser.parse_args()
    try:
        # Account management uses the same database connection as sign-in.
        uri = config.MONGODB_URI
        if not uri:
            parser.error("Configure MONGODB_URI before managing users.")
        password = ""
        if args.action in ("create", "reset"):
            # Never put passwords in command arguments or shell history.
            password = getpass("New password: ")
            if password != getpass("Confirm password: "):
                raise ValueError("Passwords do not match.")
        with MongoClient(uri, serverSelectionTimeoutMS=5000) as client:
            users = client["clear"]["users"]
            if args.action == "create":
                ensure_indexes(users)
                create_user(users, args.username, args.name, args.label, password)
            else:
                update_user(users, args.username, args.action, getattr(args, "name", password))
    except DuplicateKeyError:
        parser.error("Username or analyst label already in use.")
    except (PyMongoError, OSError):
        parser.error("MongoDB operation failed. Check connectivity and write access to clear.users.")
    except ValueError as error:
        parser.error(str(error))
    print("Account saved.")


if __name__ == "__main__":
    main()
