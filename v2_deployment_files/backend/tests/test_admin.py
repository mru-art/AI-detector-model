"""Admin login, history, dashboard, retention. Public prediction must keep working without any login."""

import os
import re
import uuid
from datetime import timedelta

from helpers import img_bytes, post

from conftest import ADMIN_PASSWORD, ADMIN_USER

DASHBOARD = ["overview", "predictions", "performance", "system"]


# ------------------------------------------------------------------ everything admin-only is locked
def test_admin_endpoints_need_login(anon):
    pid = uuid.uuid4().hex
    for path in [f"/api/dashboard/{p}" for p in DASHBOARD] + [
            "/api/analysis/history", f"/api/analysis/{pid}", f"/api/analysis/{pid}/image", "/api/auth/me"]:
        assert anon.get(path).status_code == 401, path
    assert anon.delete(f"/api/analysis/{pid}").status_code == 401


def test_no_public_system_endpoint(anon):
    assert anon.get("/api/system").status_code == 404  # server stats are dashboard-only now


# ------------------------------------------------------------------ login
def test_login_success_sets_safe_cookie(anon):
    r = anon.post("/api/auth/login", json={"username": ADMIN_USER, "password": ADMIN_PASSWORD})
    assert r.status_code == 200 and r.json() == {"username": ADMIN_USER}
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie
    assert anon.get("/api/auth/me").json() == {"username": ADMIN_USER}


def test_wrong_password_and_wrong_username_look_the_same(anon):
    a = anon.post("/api/auth/login", json={"username": ADMIN_USER, "password": "nope-nope-nope"})
    b = anon.post("/api/auth/login", json={"username": "nobody", "password": "nope-nope-nope"})
    assert a.status_code == b.status_code == 401
    assert a.json() == b.json()
    assert "set-cookie" not in a.headers


def test_logout_ends_session(admin):
    assert admin.get("/api/auth/me").status_code == 200
    assert admin.post("/api/auth/logout").status_code == 200
    admin.cookies.clear()  # the browser would drop the deleted cookie
    assert admin.get("/api/auth/me").status_code == 401


def test_tampered_cookie_rejected(anon):
    anon.cookies.set("scram_admin", "1.garbage.signature")
    assert anon.get("/api/dashboard/overview").status_code == 401


def test_lockout_after_repeated_failures(anon):
    for _ in range(8):
        assert anon.post("/api/auth/login", json={"username": ADMIN_USER, "password": "wrong-wrong"}).status_code == 401
    r = anon.post("/api/auth/login", json={"username": ADMIN_USER, "password": ADMIN_PASSWORD})
    assert r.status_code == 429 and int(r.headers["retry-after"]) > 0


def test_disabled_admin_cannot_log_in(anon):
    from app.database import session_scope
    from app.models import User
    from sqlalchemy import select

    with session_scope() as db:
        db.scalar(select(User).where(User.username == ADMIN_USER)).is_active = False
    try:
        r = anon.post("/api/auth/login", json={"username": ADMIN_USER, "password": ADMIN_PASSWORD})
        assert r.status_code == 401
    finally:
        with session_scope() as db:
            db.scalar(select(User).where(User.username == ADMIN_USER)).is_active = True


def test_password_is_hashed():
    from app.database import session_scope
    from app.models import User
    from sqlalchemy import select

    with session_scope() as db:
        h = db.scalar(select(User).where(User.username == ADMIN_USER)).password_hash
    assert h.startswith("$argon2") and ADMIN_PASSWORD not in h


# ------------------------------------------------------------------ history, image, delete
def test_visitor_prediction_appears_in_admin_history(anon, admin, upload_dir):
    anon.cookies.clear()
    r = post(anon, img_bytes((640, 480), "PNG"), "../../evil.png", "image/png")  # hostile visitor file name
    assert r.status_code == 200
    pid = r.json()["id"]

    from app.auth import login_limiter
    login_limiter.reset("testclient")
    admin.post("/api/auth/login", json={"username": ADMIN_USER, "password": ADMIN_PASSWORD})

    h = admin.get("/api/analysis/history?limit=100").json()
    row = next(i for i in h["items"] if i["id"] == pid)
    assert row["predicted_class"] in ("AI", "REAL") and row["has_image"] is True
    assert row["image"] == {"width": 640, "height": 480, "format": "PNG", "size_bytes": row["image"]["size_bytes"]}

    # Stored under a server-made name only
    names = os.listdir(upload_dir)
    assert f"{pid}.png" in names
    assert all(re.fullmatch(r"[0-9a-f]{32}\.(jpg|png|webp)", n) for n in names)

    one = admin.get(f"/api/analysis/{pid}")
    assert one.status_code == 200 and one.json()["id"] == pid

    img = admin.get(f"/api/analysis/{pid}/image")
    assert img.status_code == 200 and img.headers["content-type"] == "image/png"
    assert "no-store" in img.headers["cache-control"] and img.headers["x-content-type-options"] == "nosniff"


def test_history_filter_and_paging(admin):
    for _ in range(3):
        admin.cookies.clear()
        assert post(admin, img_bytes((300, 300))).status_code == 200
    from app.auth import login_limiter
    login_limiter.reset("testclient")
    admin.post("/api/auth/login", json={"username": ADMIN_USER, "password": ADMIN_PASSWORD})

    page1 = admin.get("/api/analysis/history?limit=2&offset=0").json()
    page2 = admin.get("/api/analysis/history?limit=2&offset=2").json()
    assert len(page1["items"]) == 2 and page1["total"] >= 3
    assert {i["id"] for i in page1["items"]}.isdisjoint({i["id"] for i in page2["items"]})
    times = [i["created_at"] for i in page1["items"]]
    assert times == sorted(times, reverse=True)  # newest first

    ai = admin.get("/api/analysis/history?predicted_class=AI&limit=100").json()
    assert all(i["predicted_class"] == "AI" for i in ai["items"])
    assert admin.get("/api/analysis/history?predicted_class=bogus").status_code == 422
    assert admin.get("/api/analysis/history?limit=1000").status_code == 422


def test_delete_removes_row_and_file(admin, upload_dir):
    admin.cookies.clear()
    pid = post(admin, img_bytes((300, 300))).json()["id"]
    from app.auth import login_limiter
    login_limiter.reset("testclient")
    admin.post("/api/auth/login", json={"username": ADMIN_USER, "password": ADMIN_PASSWORD})

    assert any(n.startswith(pid) for n in os.listdir(upload_dir))
    assert admin.delete(f"/api/analysis/{pid}").status_code == 200
    assert not any(n.startswith(pid) for n in os.listdir(upload_dir))
    assert admin.get(f"/api/analysis/{pid}").status_code == 404
    assert admin.delete(f"/api/analysis/{pid}").status_code == 404


def test_bad_ids_are_404_not_500(admin):
    for bad in ["not-a-uuid", "../../etc/passwd", "0" * 32]:
        assert admin.get(f"/api/analysis/{bad}").status_code == 404
        assert admin.get(f"/api/analysis/{bad}/image").status_code in (404,)


# ------------------------------------------------------------------ dashboard
def test_dashboard_numbers(admin):
    ov = admin.get("/api/dashboard/overview").json()
    assert ov["total"] >= 1 and ov["ai"] + ov["real"] == ov["total"]
    assert 0.5 <= ov["avg_confidence"] <= 1 and ov["avg_inference_ms"] >= 0
    assert ov["last_24h"] >= 1 and ov["stored_images"] >= 1 and ov["stored_bytes"] > 0
    assert ov["database"] in ("sqlite", "postgresql")

    pr = admin.get("/api/dashboard/predictions").json()
    assert len(pr["daily"]) == 30
    assert sum(d["ai"] + d["real"] for d in pr["daily"]) >= 1
    assert sum(b["count"] for b in pr["ai_probability_histogram"]) >= 1

    pf = admin.get("/api/dashboard/performance").json()
    assert pf["inference"]["count"] >= 1 and pf["inference"]["p95_ms"] >= pf["inference"]["p50_ms"]
    assert pf["api"]["requests"] >= 1 and 0 <= pf["api"]["error_rate"] <= 1
    assert any(e["path"] == "/api/analysis/predict" for e in pf["api"]["endpoints"])

    sy = admin.get("/api/dashboard/system").json()
    cur = sy["current"]
    assert 0 <= cur["ram_percent"] <= 100 and 0 <= cur["disk_percent"] <= 100 and cur["cpu_cores"] >= 1
    assert isinstance(sy["gpu"]["available"], bool) and sy["app_uptime_s"] >= 0


def test_system_samples_are_stored_and_listed(admin):
    from app.monitoring import system_metrics

    system_metrics.record_sample()
    system_metrics.record_sample()
    series = admin.get("/api/dashboard/system").json()["series"]
    assert len(series) >= 1 and {"t", "cpu", "ram", "disk"} <= set(series[0])


# ------------------------------------------------------------------ timezones (a real bug on PostgreSQL)
def test_aware_converts_any_timezone_to_utc():
    from datetime import datetime, timezone

    from app.models import aware

    ist = timezone(timedelta(hours=5, minutes=30))
    assert aware(datetime(2026, 12, 17, 2, 16, tzinfo=ist)) == datetime(2026, 12, 16, 20, 46, tzinfo=timezone.utc)
    assert aware(datetime(2026, 12, 16, 20, 46)).tzinfo == timezone.utc  # naive means UTC (SQLite)


def test_daily_counts_follow_the_viewers_local_day(admin):
    from datetime import datetime, timezone

    from app.database import session_scope
    from app.models import Prediction, utcnow

    # 20:00 UTC yesterday is already the next calendar day in India (UTC+5:30), and always in the past
    created = datetime.combine(utcnow().date() - timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc) + timedelta(hours=20)
    with session_scope() as db:
        db.add(Prediction(
            id=uuid.uuid4(), predicted_class="AI", confidence_score=0.9, real_probability=0.1, ai_probability=0.9,
            inference_time_ms=1, image_size_bytes=1, image_width=1, image_height=1, image_format="PNG",
            model_version="t", created_at=created))

    def count_on(day, offset):
        days = admin.get(f"/api/dashboard/predictions?tz_offset_min={offset}").json()["daily"]
        return next((d["ai"] for d in days if d["date"] == day.isoformat()), None)

    local_day = (created + timedelta(minutes=330)).date()
    assert count_on(created.date(), 0) >= 1                  # as seen from UTC
    assert local_day != created.date()
    assert (count_on(local_day, 330) or 0) >= 1              # as seen from India: next calendar day
    assert admin.get("/api/dashboard/predictions?tz_offset_min=99999").status_code == 422


# ------------------------------------------------------------------ retention
def test_retention_removes_old_images_but_keeps_statistics(admin, upload_dir):
    from app.database import session_scope
    from app.models import Prediction, utcnow
    from app.services.predictions import purge_expired_images

    pid = uuid.uuid4()
    name = f"{pid.hex}.jpg"
    (upload_dir / name).write_bytes(img_bytes())
    with session_scope() as db:
        db.add(Prediction(
            id=pid, image_filename=name, image_storage_path=name, predicted_class="REAL",
            confidence_score=0.9, real_probability=0.9, ai_probability=0.1, inference_time_ms=500,
            image_size_bytes=1000, image_width=10, image_height=10, image_format="JPEG", model_version="t",
            created_at=utcnow() - timedelta(days=45)))

    with session_scope() as db:
        assert purge_expired_images(db, upload_dir, 30) >= 1
    assert not (upload_dir / name).exists()

    row = admin.get(f"/api/analysis/{pid.hex}").json()
    assert row["status"] == "image_expired" and row["has_image"] is False
    assert admin.get(f"/api/analysis/{pid.hex}/image").status_code == 404

    with session_scope() as db:  # recent images are untouched, and 0 means keep forever
        assert purge_expired_images(db, upload_dir, 0) == 0


# ------------------------------------------------------------------ resilience
def test_database_failure_does_not_block_visitors(anon, upload_dir, monkeypatch):
    import app.api.analysis as analysis

    def boom():
        raise RuntimeError("database is down")

    monkeypatch.setattr(analysis, "session_scope", boom)
    before = set(os.listdir(upload_dir))
    r = post(anon, img_bytes((300, 300)))
    assert r.status_code == 200 and r.json()["saved"] is False
    assert set(os.listdir(upload_dir)) == before  # no orphaned image left behind
