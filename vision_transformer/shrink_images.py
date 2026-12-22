"""Shrink oversized images of ONE domain folder (in place) so training can read them quickly and real/AI sizes are comparable.

Only images whose LONGER side is above the limit are changed (shrunk, aspect ratio kept); smaller images are not touched.
The file format stays the same (PNG stays PNG, JPEG stays JPEG at quality 95).

How to use: 1) set DOMAIN (and the limits)  2) run once with DRY_RUN = True: it prints, per folder, how many images are above the limit
and the biggest size found  3) set DRY_RUN = False and run again.
Back up first if you want to keep the originals: this overwrites the big files."""
import os
from multiprocessing import Pool

from PIL import Image

# ----------------------------------------------------------------------------- edit these
from config import DATASETS_DIR, DOMAIN as _DOMAIN
DOMAIN = _DOMAIN                     # which domain folder of datasets/ to shrink (default: the one set in config.py)
DATA_DIR = os.path.join(DATASETS_DIR, DOMAIN)
DEFAULT_MAX_SIDE = 1024              # longest allowed side in pixels for EVERY source folder of the domain
FOLDER_MAX_SIDE = {                  # optional: a different limit for single folders, e.g. "ai_sdxl_oil": 768
}
DRY_RUN = True
WORKERS = max(1, (os.cpu_count() or 2) - 1)
# ------------------------------------------------------------------------------------

Image.MAX_IMAGE_PIXELS = None        # this is your own dataset: do not stop at the "decompression bomb" limit
SPLITS = ("train", "validation", "test")
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def lp(path):
    """Windows extended-length path (works for paths longer than 260 characters); unchanged on other systems."""
    if os.name != "nt":
        return path
    path = os.path.abspath(path)
    return path if path.startswith("\\\\?\\") else "\\\\?\\" + path


def shrink_one(job):
    path, limit = job
    tmp = path + ".tmp" + os.path.splitext(path)[1]
    try:
        with Image.open(lp(path)) as im:
            if max(im.size) <= limit:
                return 0
            scale = limit / max(im.size)
            small = im.convert("RGB").resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.LANCZOS)
        if os.path.splitext(path)[1].lower() in (".jpg", ".jpeg"):
            small.save(lp(tmp), quality=95)
        else:
            small.save(lp(tmp))
        os.replace(lp(tmp), lp(path))
        return 1
    except Exception as e:
        print(f"[skipped] {path}: {e}")
        if os.path.exists(lp(tmp)):
            os.remove(lp(tmp))
        return 0


def main():
    jobs, report = [], []
    for split in SPLITS:
        split_dir = os.path.join(DATA_DIR, split)
        folders = sorted(f.name for f in os.scandir(split_dir) if f.is_dir()) if os.path.isdir(split_dir) else []
        for folder in folders:
            limit = FOLDER_MAX_SIDE.get(folder, DEFAULT_MAX_SIDE)
            d = os.path.join(split_dir, folder)
            n = big = biggest = 0
            for f in os.scandir(d):
                if not f.is_file() or os.path.splitext(f.name)[1].lower() not in IMG_EXT:
                    continue
                try:
                    with Image.open(lp(f.path)) as im:           # reads only the header: fast
                        side = max(im.size)
                except Exception:
                    continue
                n += 1
                biggest = max(biggest, side)
                if side > limit:
                    big += 1
                    jobs.append((f.path, limit))
            report.append((split, folder, n, big, biggest, limit))
    print(f"{'split':12s}{'folder':20s}{'images':>8s}{'above limit':>13s}{'largest side':>14s}{'limit':>8s}")
    for split, folder, n, big, biggest, limit in report:
        print(f"{split:12s}{folder:20s}{n:8d}{big:13d}{biggest:14d}{limit:8d}")
    print(f"\n{len(jobs)} images would be shrunk.")
    if DRY_RUN or not jobs:
        print("DRY_RUN = True -> nothing was changed." if DRY_RUN else "Nothing to do.")
        return
    with Pool(WORKERS) as pool:
        done = sum(pool.imap_unordered(shrink_one, jobs, chunksize=16))
    print(f"Shrunk {done} images. Next: python check_dataset.py --domain {DOMAIN}")


if __name__ == "__main__":
    main()
