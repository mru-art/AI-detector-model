from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from ..auth import current_admin
from ..database import get_db
from ..services import stats

# Every route here requires the administrator to be logged in.
router = APIRouter(prefix="/api/dashboard", tags=["dashboard"], dependencies=[Depends(current_admin)])


@router.get("/overview")
def overview(db: Session = Depends(get_db)):
    return stats.overview(db)


@router.get("/predictions")
def predictions(tz_offset_min: int = Query(0, ge=-840, le=840), db: Session = Depends(get_db)):
    """`tz_offset_min`: the browser's UTC offset in minutes (e.g. 330 for India), so days match the viewer's."""
    return stats.prediction_stats(db, tz_offset_min=tz_offset_min)


@router.get("/performance")
def performance(db: Session = Depends(get_db)):
    return stats.performance(db)


@router.get("/system")
def system(db: Session = Depends(get_db)):
    return stats.system(db)
