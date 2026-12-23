"""Small helpers (taken from the v2 notebook)."""
import hashlib
import io
import json
import posixpath
import re
from pathlib import Path

import art_datasets as ad          # the project's labelling and split helpers

from . import settings as S


def sig_of(*parts):
    return hashlib.sha1(json.dumps(list(parts)).encode()).hexdigest()[:6]


def harmonize_bytes(data, max_side=None, quality=None):
    """Shrink so the short side is at most max_side, then save as JPEG. Used for training images,
    for your test images, and (with the backend patch) in the app, so all three match."""
    from PIL import Image, ImageFile, ImageOps
    max_side = max_side or S.MAX_SIDE
    quality = quality or S.JPEG_QUALITY
    ImageFile.LOAD_TRUNCATED_IMAGES, Image.MAX_IMAGE_PIXELS = True, None
    with Image.open(io.BytesIO(data)) as im:
        w, h = im.size
        if min(w, h) > max_side:                     # JPEGs decode straight at a smaller size: much faster
            im.draft("RGB", (max(1, w * max_side // min(w, h)), max(1, h * max_side // min(w, h))))
        img = ImageOps.exif_transpose(im).convert("RGB")
    w, h = img.size
    if min(w, h) > max_side:
        s = max_side / min(w, h)
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def is_image(name):
    base = posixpath.basename(name)
    return (Path(base).suffix.lower() in ad.IMG_EXT | {".webp"} and not base.startswith("._")
            and "__MACOSX" not in name)


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")[:28] or "unknown"
