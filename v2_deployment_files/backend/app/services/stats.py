"""Queries behind the admin dashboard. Grouping is done in Python so the same code runs on PostgreSQL and SQLite."""

from __future__ import annotations

import math
import time
from datetime import datetime, time as dtime, timedelta, timezone

import psutil
import torch
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..config import BACKEND_DIR
from ..database import status as db_status
from ..models import Prediction, SystemMetric, aware, utcnow
from ..monitoring.api_stats import api_stats, percentile

STARTED = time.time()


def overview(db: Session) -> dict:
    total = db.scalar(select(func.count()).select_from(Prediction)) or 0
    ai = db.scalar(select(func.count()).select_from(Prediction).where(Prediction.predicted_class == "AI")) or 0
    avg_conf, avg_ms = db.execute(
        select(func.avg(Prediction.confidence_score), func.avg(Prediction.inference_time_ms))).one()
    last_24h = db.scalar(select(func.count()).select_from(Prediction).where(
        Prediction.created_at >= utcnow() - timedelta(hours=24))) or 0
    stored_count, stored_bytes = db.execute(
        select(func.count(), func.coalesce(func.sum(Prediction.image_size_bytes), 0))
        .where(Prediction.image_storage_path.is_not(None))).one()
    return {
        "total": total,
        "ai": ai,
        "real": total - ai,
        "avg_confidence": float(avg_conf) if avg_conf is not None else None,
        "avg_inference_ms": float(avg_ms) if avg_ms is not None else None,
        "last_24h": last_24h,
        "stored_images": stored_count,
        "stored_bytes": int(stored_bytes),
        "database": db_status["dialect"],
        "uptime_s": int(time.time() - STARTED),
    }


def prediction_stats(db: Session, days: int = 30, tz_offset_min: int = 0) -> dict:
    """Daily counts. Days are the viewer's local days: `tz_offset_min` is their UTC offset in minutes."""
    offset = timedelta(minutes=tz_offset_min)
    first_day = (utcnow() + offset).date() - timedelta(days=days - 1)
    start = datetime.combine(first_day, dtime.min, tzinfo=timezone.utc) - offset  # local midnight, in UTC
    rows = db.execute(select(Prediction.created_at, Prediction.predicted_class)
                      .where(Prediction.created_at >= start)).all()
    buckets = {first_day + timedelta(days=i): [0, 0] for i in range(days)}  # [ai, real]
    for ts, cls in rows:
        day = (aware(ts) + offset).date()
        if day in buckets:
            buckets[day][0 if cls == "AI" else 1] += 1

    probs = db.scalars(select(Prediction.ai_probability)
                       .order_by(Prediction.created_at.desc()).limit(5000)).all()
    hist = [0] * 10
    for p in probs:
        hist[min(9, int(p * 10))] += 1

    return {
        "daily": [{"date": d.isoformat(), "ai": a, "real": r} for d, (a, r) in buckets.items()],
        "ai_probability_histogram": [{"from": i * 10, "to": (i + 1) * 10, "count": c} for i, c in enumerate(hist)],
    }


def performance(db: Session) -> dict:
    rows = db.execute(select(Prediction.created_at, Prediction.inference_time_ms)
                      .order_by(Prediction.created_at.desc()).limit(1000)).all()
    times = [float(r[1]) for r in rows]
    return {
        "inference": {
            "count": len(times),
            "avg_ms": (sum(times) / len(times)) if times else None,
            "p50_ms": percentile(times, 0.5),
            "p95_ms": percentile(times, 0.95),
            "max_ms": max(times) if times else None,
            "series": [{"t": aware(r[0]).isoformat(), "ms": r[1]} for r in reversed(rows[:200])],
        },
        "api": api_stats.summary(),
    }


def _downsample(rows: list, n: int) -> list[dict]:
    size = max(1, math.ceil(len(rows) / n))
    out = []
    for i in range(0, len(rows), size):
        chunk = rows[i:i + size]
        out.append({
            "t": aware(chunk[len(chunk) // 2][0]).isoformat(),
            "cpu": sum(r[1] for r in chunk) / len(chunk),
            "ram": sum(r[2] for r in chunk) / len(chunk),
            "disk": sum(r[3] for r in chunk) / len(chunk),
        })
    return out


def system(db: Session) -> dict:
    vm = psutil.virtual_memory()
    du = psutil.disk_usage(str(BACKEND_DIR))
    rows = db.execute(
        select(SystemMetric.recorded_at, SystemMetric.cpu_usage, SystemMetric.memory_usage, SystemMetric.disk_usage)
        .where(SystemMetric.recorded_at >= utcnow() - timedelta(hours=24))
        .order_by(SystemMetric.recorded_at)).all()
    cuda = torch.cuda.is_available()
    return {
        "current": {
            "cpu_percent": psutil.cpu_percent(interval=None),
            "cpu_cores": psutil.cpu_count(),
            "ram_percent": vm.percent,
            "ram_used_gb": vm.used / 1e9,
            "ram_total_gb": vm.total / 1e9,
            "disk_percent": du.percent,
            "disk_used_gb": du.used / 1e9,
            "disk_total_gb": du.total / 1e9,
            "api_process_mb": psutil.Process().memory_info().rss / 1e6,
        },
        "gpu": {"available": cuda, "name": torch.cuda.get_device_name(0) if cuda else None},
        "server_uptime_s": int(time.time() - psutil.boot_time()),
        "app_uptime_s": int(time.time() - STARTED),
        "series": _downsample(rows, 144) if rows else [],
    }
