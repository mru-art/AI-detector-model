"""Small helpers shared by the dataset-preparation scripts (build_domain.py, hf_export.py, migrate_old_dataset.py,
check_dataset.py). Nothing here is needed for training itself."""
import hashlib
import os

import numpy as np
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
SPLITS = ("train", "validation", "test")
Image.MAX_IMAGE_PIXELS = None            # your own datasets: do not stop at the "decompression bomb" limit


def lp(path):
    """Windows 'extended-length' form of a path (lets Windows handle paths longer than 260 characters).
    On other systems the path is returned unchanged."""
    if os.name != "nt":
        return path
    path = os.path.abspath(path)
    if path.startswith("\\\\?\\"):
        return path
    if path.startswith("\\\\"):                                   # network path \\server\share
        return "\\\\?\\UNC\\" + path[2:]
    return "\\\\?\\" + path


def list_images(folder):
    """All image files below `folder` (sub-folders included), sorted."""
    out = []
    for root, _dirs, files in os.walk(folder):
        out += [os.path.join(root, f) for f in files if os.path.splitext(f)[1].lower() in IMG_EXT]
    return sorted(out)


def dhash(path):
    """'Difference hash' (256 bits): the same for a picture and its resized / re-compressed copies.
    Returns None for unreadable images and for almost flat ones (a blank page would 'match' every other blank page)."""
    try:
        with Image.open(lp(path)) as im:
            im.draft("L", (128, 128))                             # JPEG: decode at reduced size, much faster
            small = im.convert("L").resize((17, 16), Image.LANCZOS)
        px = np.asarray(small, dtype=np.int16)
        if px.std() < 2.0:
            return None
        return int.from_bytes(np.packbits((px[:, 1:] > px[:, :-1]).flatten()).tobytes(), "big")
    except Exception:
        return None


def md5_of_file(path, block=1 << 20):
    """Hash of the file's bytes: finds byte-identical copies only (no false alarms)."""
    h = hashlib.md5()
    try:
        with open(lp(path), "rb") as f:
            for chunk in iter(lambda: f.read(block), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return None
