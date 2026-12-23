"""CPU, memory and disk readings, sampled into the system_metrics table."""

from __future__ import annotations

from datetime import timedelta

import psutil
from sqlalchemy import delete
from sqlalchemy.orm import Session

from ..config import BACKEND_DIR
from ..database import session_scope
from ..models import SystemMetric, utcnow


def prime() -> None:
    psutil.cpu_percent(interval=None)  # the first reading is meaningless; later ones cover the gap since


def sample() -> dict:
    return {
        "cpu": psutil.cpu_percent(interval=None),
        "ram": psutil.virtual_memory().percent,
        "disk": psutil.disk_usage(str(BACKEND_DIR)).percent,
    }


def record_sample() -> None:
    s = sample()
    with session_scope() as db:
        db.add(SystemMetric(cpu_usage=s["cpu"], memory_usage=s["ram"], disk_usage=s["disk"], gpu_usage=None))


def prune(db: Session, days: int = 7) -> int:
    res = db.execute(delete(SystemMetric).where(SystemMetric.recorded_at < utcnow() - timedelta(days=days)))
    return res.rowcount or 0
