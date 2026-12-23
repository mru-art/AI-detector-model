"""Engine and session handling. Synchronous SQLAlchemy: FastAPI runs plain `def` endpoints in a thread pool."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

LOGGER = logging.getLogger(__name__)

REQUIRED_TABLES = ("users", "predictions", "system_metrics")

engine: Engine | None = None
_Session: sessionmaker | None = None
status: dict = {"ok": False, "dialect": None, "error": None}


def normalize_url(url: str) -> str:
    """Accept the common `postgresql://` spelling and use the psycopg 3 driver for it."""
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    if url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://"):]
    return url


def init_db(url: str) -> Engine:
    global engine, _Session
    if engine is not None:
        engine.dispose()
    url = normalize_url(url)
    kwargs: dict = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    engine = create_engine(url, **kwargs)
    _Session = sessionmaker(engine, expire_on_commit=False)
    return engine


def check_db() -> bool:
    """Record whether the database is reachable and migrated. Never raises."""
    assert engine is not None
    status["dialect"] = engine.dialect.name
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        existing = set(inspect(engine).get_table_names())
        missing = [t for t in REQUIRED_TABLES if t not in existing]
        if missing:
            status.update(ok=False, error="The database tables don't exist yet. Run: alembic upgrade head")
        else:
            status.update(ok=True, error=None)
    except Exception as exc:  # connection refused, bad password, wrong database name...
        status.update(ok=False, error=f"Cannot connect to the database ({type(exc).__name__}).")
        LOGGER.warning("Database check failed: %s", exc)
    if not status["ok"]:
        LOGGER.warning("Database not ready: %s", status["error"])
    return status["ok"]


def get_db() -> Iterator[Session]:
    if _Session is None:
        raise RuntimeError("Database not initialised")
    with _Session() as db:
        yield db


@contextmanager
def session_scope() -> Iterator[Session]:
    if _Session is None:
        raise RuntimeError("Database not initialised")
    with _Session() as db:
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
