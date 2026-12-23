"""Settings, read from environment variables or from backend/.env (see .env.example)."""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BACKEND_DIR / ".env")  # real environment variables win over the file

# Used only when SECRET_KEY is not set: sessions then end every time the server restarts.
EPHEMERAL_SECRET = secrets.token_urlsafe(48)


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


def _path(name: str, default: Path) -> Path:
    p = Path(os.getenv(name, str(default))).expanduser()
    return p if p.is_absolute() else BACKEND_DIR / p  # relative paths are relative to backend/


@dataclass(frozen=True)
class Settings:
    # Checkpoint produced by the Kaggle notebook (best_model.pth)
    model_path: Path = field(default_factory=lambda: _path("MODEL_PATH", BACKEND_DIR / "checkpoints" / "best_model.pth"))
    device: str = field(default_factory=lambda: os.getenv("DEVICE", "cpu"))
    torch_threads: int = field(default_factory=lambda: _int("TORCH_THREADS", 0))  # 0 = PyTorch default

    # Upload limits (server-side validation is authoritative)
    max_upload_mb: int = field(default_factory=lambda: _int("MAX_UPLOAD_MB", 15))
    max_pixels: int = field(default_factory=lambda: _int("MAX_PIXELS", 40_000_000))
    min_side: int = field(default_factory=lambda: _int("MIN_SIDE", 64))

    # Keep uploaded images (private, admin-only) so the dashboard can show history.
    store_uploads: bool = field(default_factory=lambda: _bool("STORE_UPLOADS", True))
    upload_dir: Path = field(default_factory=lambda: _path("UPLOAD_DIR", BACKEND_DIR / "storage" / "uploads"))
    retention_days: int = field(default_factory=lambda: _int("RETENTION_DAYS", 30))  # 0 = keep forever

    # Database: SQLite file by default so the app runs out of the box; use PostgreSQL for real deployments.
    database_url: str = field(default_factory=lambda: os.getenv(
        "DATABASE_URL", f"sqlite:///{BACKEND_DIR / 'storage' / 'scram.db'}"))

    # Admin sessions
    secret_key: str | None = field(default_factory=lambda: os.getenv("SECRET_KEY") or None)
    cookie_secure: bool = field(default_factory=lambda: _bool("COOKIE_SECURE", False))  # true behind HTTPS
    session_hours: int = field(default_factory=lambda: _int("SESSION_HOURS", 12))

    cors_origins: list[str] = field(default_factory=lambda: [
        o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",") if o.strip()])

    rate_limit_per_min: int = field(default_factory=lambda: _int("RATE_LIMIT_PER_MIN", 30))
    metrics_interval_s: int = field(default_factory=lambda: _int("METRICS_INTERVAL_S", 60))


def get_settings() -> Settings:
    return Settings()
