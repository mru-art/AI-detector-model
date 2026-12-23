"""Admin commands, run from backend/:

    python -m app.cli create-admin          create the administrator (asks for a password)
    python -m app.cli set-password          change an administrator's password
    python -m app.cli check-db              confirm the database connection and tables
"""

from __future__ import annotations

import argparse
import getpass
import sys

from .auth import MIN_PASSWORD_LENGTH, find_user, hash_password
from .config import get_settings
from .database import check_db, init_db, session_scope, status
from .models import User


def _ask_password() -> str:
    while True:
        pw = getpass.getpass(f"Password (at least {MIN_PASSWORD_LENGTH} characters): ")
        if len(pw) < MIN_PASSWORD_LENGTH:
            print(f"Too short: use at least {MIN_PASSWORD_LENGTH} characters.")
            continue
        if pw != getpass.getpass("Repeat password: "):
            print("The passwords don't match. Try again.")
            continue
        return pw


def _open() -> None:
    init_db(get_settings().database_url)
    if not check_db():
        sys.exit(f"Database problem: {status['error']}")


def create_admin(args) -> None:
    _open()
    with session_scope() as db:
        if find_user(db, args.username):
            sys.exit(f"User '{args.username}' already exists. Use set-password to change the password.")
        db.add(User(username=args.username, email=args.email, password_hash=hash_password(_ask_password())))
    print(f"Created administrator '{args.username}'. Log in from the 'Admin' link at the bottom of the site.")


def set_password(args) -> None:
    _open()
    with session_scope() as db:
        user = find_user(db, args.username)
        if user is None:
            sys.exit(f"No user named '{args.username}'. Use create-admin first.")
        user.password_hash = hash_password(_ask_password())
    print(f"Password changed for '{args.username}'.")


def check(_args) -> None:
    init_db(get_settings().database_url)
    ok = check_db()
    print(f"Database: {status['dialect']}, {'OK' if ok else 'NOT READY'}")
    if not ok:
        sys.exit(status["error"])


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m app.cli")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create-admin")
    c.add_argument("--username", default="admin")
    c.add_argument("--email", default=None)
    c.set_defaults(fn=create_admin)
    s = sub.add_parser("set-password")
    s.add_argument("--username", default="admin")
    s.set_defaults(fn=set_password)
    sub.add_parser("check-db").set_defaults(fn=check)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
