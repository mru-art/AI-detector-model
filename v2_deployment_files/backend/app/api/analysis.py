from __future__ import annotations

import logging
import time
import uuid
from collections import defaultdict, deque
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..auth import current_admin
from ..config import get_settings
from ..database import get_db, session_scope
from ..inference.detector import ModelNotReady, detector
from ..models import Prediction
from ..services import predictions as repo
from ..services.image_validation import InvalidUpload, ValidatedImage, validate_image

LOGGER = logging.getLogger(__name__)
router = APIRouter(prefix="/api/analysis", tags=["analysis"])

_hits: dict[str, deque[float]] = defaultdict(deque)


def _rate_limit(ip: str, per_min: int) -> None:
    now = time.monotonic()
    q = _hits[ip]
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= per_min:
        raise HTTPException(429, "Too many requests. Please wait a moment and try again.")
    q.append(now)


async def _read_limited(file: UploadFile, max_bytes: int) -> bytes:
    """Read the upload in chunks and stop as soon as it exceeds the limit."""
    chunks, total = [], 0
    while chunk := await file.read(1024 * 1024):
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(413, f"The file is larger than {max_bytes // (1024 * 1024)} MB.")
        chunks.append(chunk)
    return b"".join(chunks)


def _record(pid: uuid.UUID, created_at: datetime, valid: ValidatedImage, result: dict,
            data: bytes, model_version: str) -> bool:
    """Store the image (if enabled) and the database row. Returns False instead of raising, so a
    database problem never stops a visitor from getting their result."""
    s = get_settings()
    stored_name: str | None = None
    try:
        if s.store_uploads:
            s.upload_dir.mkdir(parents=True, exist_ok=True)
            stored_name = f"{pid.hex}.{repo.EXTENSIONS[valid.format]}"  # never the visitor's file name
            (s.upload_dir / stored_name).write_bytes(data)
        with session_scope() as db:
            repo.save_prediction(db, pid=pid, created_at=created_at, valid=valid, result=result,
                                 stored_name=stored_name, model_version=model_version)
        return True
    except Exception as exc:
        LOGGER.warning("Could not save prediction %s: %s", pid.hex, exc)
        if stored_name:
            (s.upload_dir / stored_name).unlink(missing_ok=True)  # don't leave an image nobody can find
        return False


# --------------------------------------------------------------------------- public: no login needed
@router.post("/predict")
async def predict(request: Request, file: UploadFile = File(...)):
    s = get_settings()
    _rate_limit(request.client.host if request.client else "unknown", s.rate_limit_per_min)

    if not detector.ready:
        raise HTTPException(503, detector.error or "The model is not loaded yet.")

    data = await _read_limited(file, s.max_upload_mb * 1024 * 1024)
    try:
        valid = validate_image(data, max_bytes=s.max_upload_mb * 1024 * 1024,
                               max_pixels=s.max_pixels, min_side=s.min_side)
    except InvalidUpload as exc:
        raise HTTPException(exc.status, str(exc)) from exc

    pid = uuid.uuid4()
    created_at = datetime.now(timezone.utc)
    try:
        result = await run_in_threadpool(detector.predict, valid.image)
    except ModelNotReady as exc:
        raise HTTPException(503, str(exc)) from exc

    model_version = detector.meta.get("path", "").rsplit("/", 1)[-1]
    saved = await run_in_threadpool(_record, pid, created_at, valid, result, data, model_version)

    return {
        "id": pid.hex,
        "created_at": created_at.isoformat(),
        "image": {"width": valid.width, "height": valid.height, "format": valid.format,
                  "size_bytes": valid.size_bytes},
        "model_version": model_version,
        "saved": saved,
        **result,
    }


# --------------------------------------------------------------------------- administrator only
def _get_or_404(db: Session, prediction_id: str) -> Prediction:
    try:
        pid = uuid.UUID(prediction_id)
    except ValueError:
        raise HTTPException(404, "No such prediction.") from None
    row = db.get(Prediction, pid)
    if row is None:
        raise HTTPException(404, "No such prediction.")
    return row


@router.get("/history", dependencies=[Depends(current_admin)])
def history(
    limit: int = Query(25, ge=1, le=100),
    offset: int = Query(0, ge=0),
    predicted_class: str | None = Query(None, pattern="^(AI|REAL)$"),
    db: Session = Depends(get_db),
):
    q = select(Prediction)
    count_q = select(func.count()).select_from(Prediction)
    if predicted_class:
        q = q.where(Prediction.predicted_class == predicted_class)
        count_q = count_q.where(Prediction.predicted_class == predicted_class)
    rows = db.scalars(q.order_by(Prediction.created_at.desc()).limit(limit).offset(offset)).all()
    return {"total": db.scalar(count_q) or 0, "limit": limit, "offset": offset,
            "items": [repo.to_dict(r) for r in rows]}


@router.get("/{prediction_id}", dependencies=[Depends(current_admin)])
def get_prediction(prediction_id: str, db: Session = Depends(get_db)):
    return repo.to_dict(_get_or_404(db, prediction_id))


@router.get("/{prediction_id}/image", dependencies=[Depends(current_admin)])
def get_image(prediction_id: str, db: Session = Depends(get_db)):
    row = _get_or_404(db, prediction_id)
    path = repo.image_file(get_settings().upload_dir, row)
    if path is None:
        raise HTTPException(404, "The image is no longer stored.")
    return FileResponse(
        path, media_type=repo.MEDIA_TYPES.get(path.suffix.lstrip("."), "application/octet-stream"),
        headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"})


@router.delete("/{prediction_id}", dependencies=[Depends(current_admin)])
def delete_prediction(prediction_id: str, db: Session = Depends(get_db)):
    row = _get_or_404(db, prediction_id)
    repo.delete_prediction(db, get_settings().upload_dir, row)
    return {"deleted": prediction_id}
