"""Public API: model loading, preprocessing, validation and response shape.

Uses a random-weight checkpoint in the notebook's format, so this checks the plumbing, not accuracy.
"""

import io
import os

from PIL import Image

from helpers import img_bytes, post


def test_ready(anon):
    assert anon.get("/health").json()["status"] == "ok"
    body = anon.get("/ready").json()
    assert body["ready"] is True and body["error"] is None
    assert body["database"]["ok"] is True
    info = anon.get("/api/model").json()
    assert info["task"] == "binary" and info["image_size"] == 224
    assert info["privacy"] == {"stores_uploads": True, "retention_days": 30}


def test_predict_ok_without_login(anon):
    r = post(anon, img_bytes())
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["prediction"] in ("AI", "REAL")
    assert abs(body["ai_probability"] + body["real_probability"] - 1) < 1e-6
    assert body["crops"]["total"] == 5
    assert len(body["id"]) == 32 and body["inference_ms"] >= 0
    assert body["saved"] is True


def test_png_and_small_padded_image(anon):
    r = post(anon, img_bytes((100, 90), "PNG"), "a.png", "image/png")
    assert r.status_code == 200, r.text
    assert any("smaller than 224" in n for n in r.json()["notes"])


def test_large_image_is_harmonized(anon):
    assert post(anon, img_bytes((2400, 1800))).status_code == 200


def test_rejects_non_image_with_image_extension(anon):
    assert post(anon, b"<html>not an image</html>", "evil.jpg").status_code == 400


def test_rejects_unsupported_format(anon):
    buf = io.BytesIO()
    Image.new("RGB", (200, 200)).save(buf, "GIF")
    assert post(anon, buf.getvalue(), "a.gif", "image/gif").status_code == 415


def test_rejects_truncated(anon):
    assert post(anon, img_bytes()[:400]).status_code == 400


def test_rejects_too_big(anon):
    assert post(anon, b"\xff\xd8" + os.urandom(3 * 1024 * 1024)).status_code == 413


def test_rejects_tiny_image(anon):
    assert post(anon, img_bytes((20, 20))).status_code == 400


def test_rejects_empty(anon):
    assert post(anon, b"").status_code == 400


def test_rejected_uploads_store_nothing(anon, upload_dir):
    before = set(os.listdir(upload_dir))
    assert post(anon, b"not an image").status_code == 400
    assert post(anon, img_bytes((20, 20))).status_code == 400
    assert set(os.listdir(upload_dir)) == before
