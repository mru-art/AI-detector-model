"""Saving, serialising and deleting prediction records and their stored images."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import Prediction, aware, utcnow
from .image_validation import ValidatedImage

LOGGER = logging.getLogger(__name__)

EXTENSIONS = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}
MEDIA_TYPES = {"jpg": "image/jpeg", "png": "image/png", "webp": "image/webp"}


def save_prediction(db: Session, *, pid: uuid.UUID, created_at: datetime, valid: ValidatedImage,
                    result: dict, stored_name: str | None, model_version: str) -> Prediction:
    row = Prediction(
        id=pid,
        image_filename=stored_name,
        image_storage_path=stored_name,
        predicted_class=result["prediction"],
        confidence_score=result["confidence"],
        real_probability=result["real_probability"],
        ai_probability=result["ai_probability"],
        inference_time_ms=result["inference_ms"],
        image_size_bytes=valid.size_bytes,
        image_width=valid.width,
        image_height=valid.height,
        image_format=valid.format,
        model_version=model_version[:128],
        status="completed",
        created_at=created_at,
    )
    db.add(row)
    db.commit()
    return row


def to_dict(p: Prediction) -> dict:
    return {
        "id": p.id.hex,
        "created_at": aware(p.created_at).isoformat(),
        "predicted_class": p.predicted_class,
        "confidence": p.confidence_score,
        "ai_probability": p.ai_probability,
        "real_probability": p.real_probability,
        "inference_ms": p.inference_time_ms,
        "image": {"width": p.image_width, "height": p.image_height, "format": p.image_format,
                  "size_bytes": p.image_size_bytes},
        "has_image": bool(p.image_storage_path),
        "status": p.status,
        "model_version": p.model_version,
    }


def image_file(upload_dir: Path, p: Prediction) -> Path | None:
    """The stored image's path, or None. Refuses anything that resolves outside the upload folder."""
    if not p.image_storage_path:
        return None
    root = upload_dir.resolve()
    path = (root / p.image_storage_path).resolve()
    if root not in path.parents or not path.is_file():
        return None
    return path


def delete_prediction(db: Session, upload_dir: Path, p: Prediction) -> None:
    path = image_file(upload_dir, p)
    if path is not None:
        path.unlink(missing_ok=True)
    db.delete(p)
    db.commit()


def purge_expired_images(db: Session, upload_dir: Path, days: int) -> int:
    """Delete stored images older than `days`. The numbers stay, so the statistics keep their history."""
    if days <= 0:
        return 0
    cutoff = utcnow() - timedelta(days=days)
    rows = db.scalars(select(Prediction).where(
        Prediction.created_at < cutoff, Prediction.image_storage_path.is_not(None))).all()
    for p in rows:
        path = image_file(upload_dir, p)
        if path is not None:
            path.unlink(missing_ok=True)
        p.image_storage_path = None
        p.image_filename = None
        p.status = "image_expired"
    db.commit()
    if rows:
        LOGGER.info("Retention: removed %d stored images older than %d days", len(rows), days)
    return len(rows)
