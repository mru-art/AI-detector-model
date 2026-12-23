"""Background loop: sample system metrics every minute and delete expired images every few hours."""

from __future__ import annotations

import asyncio
import logging
import time

from fastapi.concurrency import run_in_threadpool

from .config import get_settings
from .database import session_scope
from .monitoring import system_metrics
from .services.predictions import purge_expired_images

LOGGER = logging.getLogger(__name__)
PURGE_EVERY_S = 6 * 3600


def _purge() -> None:
    s = get_settings()
    with session_scope() as db:
        purge_expired_images(db, s.upload_dir, s.retention_days)
        system_metrics.prune(db)


async def housekeeping() -> None:
    s = get_settings()
    system_metrics.prime()
    last_purge = 0.0
    while True:
        try:
            await run_in_threadpool(system_metrics.record_sample)
            if time.monotonic() - last_purge > PURGE_EVERY_S or last_purge == 0.0:
                await run_in_threadpool(_purge)
                last_purge = time.monotonic()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # e.g. database down: keep the loop alive and try again next round
            LOGGER.warning("Housekeeping skipped: %s", exc)
        await asyncio.sleep(s.metrics_interval_s)
