"""Shared test setup.

By default the tests use a temporary SQLite file. To run them against a real PostgreSQL database:

    TEST_DATABASE_URL=postgresql://scram:PASSWORD@localhost:5432/scram_test pytest tests -q

That database is wiped at the start of the run, so use a separate one, never your real data.
"""

import os
import sys
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

ADMIN_USER = "admin"
ADMIN_PASSWORD = "correct horse battery staple"


@pytest.fixture(scope="session")
def upload_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("uploads")


@pytest.fixture(scope="session")
def client(tmp_path_factory, upload_dir):
    root = tmp_path_factory.mktemp("scram")

    from app.inference.model import create_model

    ckpt = root / "best_model.pth"
    torch.manual_seed(0)
    torch.save({
        "model": create_model(2).state_dict(),
        "class_names": ["real", "ai_generated"],
        "task": "binary",
        "config": {"image_size": 224, "preprocess": "crop", "harmonize": {"max_side": 512, "quality": 95}},
    }, ckpt)

    db_url = os.environ.get("TEST_DATABASE_URL") or f"sqlite:///{root / 'test.db'}"
    os.environ.update(
        MODEL_PATH=str(ckpt), DATABASE_URL=db_url, UPLOAD_DIR=str(upload_dir), MAX_UPLOAD_MB="2",
        RATE_LIMIT_PER_MIN="100000", SECRET_KEY="test-secret-key-test-secret-key-0123456789",
        STORE_UPLOADS="true", RETENTION_DAYS="30", METRICS_INTERVAL_S="3600",
    )

    # Fresh schema, built by the real Alembic migration (this tests the migration too).
    from alembic import command
    from alembic.config import Config
    from sqlalchemy import create_engine, text

    from app.database import normalize_url
    from app.models import Base

    engine = create_engine(normalize_url(db_url))
    Base.metadata.drop_all(engine)
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS alembic_version"))
    engine.dispose()
    cfg = Config(str(BACKEND / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND / "migrations"))
    command.upgrade(cfg, "head")

    from app.auth import hash_password
    from app.database import init_db, session_scope
    from app.main import app
    from app.models import User

    init_db(db_url)
    with session_scope() as db:
        db.add(User(username=ADMIN_USER, password_hash=hash_password(ADMIN_PASSWORD)))

    with TestClient(app) as c:
        yield c


@pytest.fixture()
def anon(client):
    """A visitor who is not logged in."""
    from app.auth import login_limiter

    login_limiter.reset("testclient")
    client.cookies.clear()
    return client


@pytest.fixture()
def admin(client):
    """The same client, logged in as the administrator."""
    from app.auth import login_limiter

    login_limiter.reset("testclient")
    client.cookies.clear()
    r = client.post("/api/auth/login", json={"username": ADMIN_USER, "password": ADMIN_PASSWORD})
    assert r.status_code == 200, r.text
    return client
