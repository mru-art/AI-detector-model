from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import OperationalError

from . import database
from .api.analysis import router as analysis_router
from .api.auth import router as auth_router
from .api.dashboard import router as dashboard_router
from .config import get_settings
from .housekeeping import housekeeping
from .inference.detector import detector
from .monitoring.api_stats import api_stats

logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger(__name__)
STARTED = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    if not s.secret_key:
        LOGGER.warning("SECRET_KEY is not set: admin sessions will end whenever the server restarts. "
                       "Set a long random value in backend/.env.")
    database.init_db(s.database_url)
    database.check_db()  # logs a clear message if the database is down or not migrated
    detector.load(s.model_path, s.device, s.torch_threads)  # once, at startup
    task = asyncio.create_task(housekeeping())
    try:
        yield
    finally:
        task.cancel()


app = FastAPI(title="S.C.R.A.M API", version="0.2.0", lifespan=lifespan)

_s = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_s.cors_origins,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)

# The dashboard polling itself would swamp the numbers it displays.
_UNTRACKED = ("/api/dashboard", "/api/auth/me", "/api/model", "/health", "/ready")


@app.middleware("http")
async def track_requests(request: Request, call_next):
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        path = request.url.path
        if path.startswith("/api/") and not path.startswith(_UNTRACKED):
            # Group by route template so every prediction ID doesn't become its own row.
            route = request.scope.get("route")
            api_stats.record(getattr(route, "path", path), status, (time.perf_counter() - start) * 1000)


@app.exception_handler(OperationalError)
async def database_unavailable(_request: Request, exc: OperationalError):
    LOGGER.warning("Database error: %s", exc)
    return JSONResponse({"detail": "The database is unavailable right now."}, status_code=503)


app.include_router(analysis_router)
app.include_router(auth_router)
app.include_router(dashboard_router)


@app.get("/health")
def health():
    return {"status": "ok", "uptime_s": int(time.time() - STARTED)}


@app.get("/ready")
def ready():
    """`ready` is about serving predictions. A database problem is reported but doesn't stop visitors."""
    if not database.status["ok"] and database.engine is not None:
        database.check_db()  # the database may have come back since startup
    db = database.status
    return {"ready": detector.ready, "error": detector.error,
            "database": {"ok": db["ok"], "dialect": db["dialect"], "error": db["error"]}}


@app.get("/api/model")
def model_info():
    """What the frontend shows on the 'Model' section and uses to render upload limits."""
    s = get_settings()
    m = detector.meta
    return {
        "ready": detector.ready,
        "error": detector.error,
        "architecture": "ViT-B/16 + MLP head",
        "task": m.get("task"),
        "classes": m.get("class_names", []),
        "image_size": m.get("image_size"),
        "preprocess": m.get("preprocess"),
        "limits": {"max_upload_mb": s.max_upload_mb, "formats": ["JPEG", "PNG", "WebP"], "min_side": s.min_side},
        # So the site can tell visitors honestly what happens to their upload.
        "privacy": {"stores_uploads": s.store_uploads, "retention_days": s.retention_days},
    }
