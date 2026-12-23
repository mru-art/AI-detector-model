"""Administrator authentication: argon2 password hashes and a signed, HttpOnly session cookie.

Public visitors never need this. Only the dashboard and history endpoints depend on `current_admin`.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict, deque

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from fastapi import Depends, HTTPException, Request
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from sqlalchemy import select
from sqlalchemy.orm import Session

from .config import EPHEMERAL_SECRET, get_settings
from .database import get_db
from .models import User

LOGGER = logging.getLogger(__name__)

COOKIE_NAME = "scram_admin"
MIN_PASSWORD_LENGTH = 10

_hasher = PasswordHasher()
# Checked when the username doesn't exist, so a wrong username and a wrong password take equally long.
_DUMMY_HASH = _hasher.hash("this-is-not-a-real-password")


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    try:
        return _hasher.verify(password_hash, password)
    except (VerificationError, InvalidHashError):
        return False


def dummy_verify(password: str) -> None:
    verify_password(_DUMMY_HASH, password)


def _serializer() -> URLSafeTimedSerializer:
    return URLSafeTimedSerializer(get_settings().secret_key or EPHEMERAL_SECRET, salt="scram-admin-session")


def make_session_token(user_id: int) -> str:
    return _serializer().dumps({"uid": user_id})


def read_session_token(token: str) -> int | None:
    try:
        data = _serializer().loads(token, max_age=get_settings().session_hours * 3600)
        return int(data["uid"])
    except (BadSignature, SignatureExpired, KeyError, ValueError, TypeError):
        return None


def current_admin(request: Request, db: Session = Depends(get_db)) -> User:
    """FastAPI dependency: the logged-in administrator, or 401."""
    token = request.cookies.get(COOKIE_NAME)
    uid = read_session_token(token) if token else None
    user = db.get(User, uid) if uid is not None else None
    if user is None or not user.is_active:
        raise HTTPException(401, "Please log in.")
    return user


class LoginLimiter:
    """Blocks an IP after too many failed logins in a window. In memory, so it resets on restart."""

    def __init__(self, max_failures: int = 8, window_s: int = 15 * 60):
        self.max_failures = max_failures
        self.window_s = window_s
        self._fails: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _trim(self, q: deque[float], now: float) -> None:
        while q and now - q[0] > self.window_s:
            q.popleft()

    def retry_after(self, ip: str) -> int:
        """Seconds until this IP may try again, or 0 if it isn't blocked."""
        now = time.monotonic()
        with self._lock:
            q = self._fails[ip]
            self._trim(q, now)
            if len(q) >= self.max_failures:
                return max(1, int(self.window_s - (now - q[0])))
            return 0

    def failure(self, ip: str) -> None:
        with self._lock:
            self._fails[ip].append(time.monotonic())

    def reset(self, ip: str) -> None:
        with self._lock:
            self._fails.pop(ip, None)


login_limiter = LoginLimiter()


def find_user(db: Session, username: str) -> User | None:
    return db.scalar(select(User).where(User.username == username))
