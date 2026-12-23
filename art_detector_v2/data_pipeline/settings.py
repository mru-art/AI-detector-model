"""Paths and data settings. Call configure() once before anything else."""
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]          # art_detector_v2/
JPEG_QUALITY = 95

DATASET = DATA = META = OUT = WORK = None
MAX_PER_CLASS = 6000          # most images taken from one folder for one label
HARMONIZE = True              # shrink and re-save every image as JPEG (keep on)
MAX_SIDE = 512
SEED = 42


def configure(dataset_dir=None, prepared_dir=None, out_dir=None, max_per_class=6000, harmonize=True,
              max_side=512, seed=42):
    global DATASET, DATA, META, OUT, WORK, MAX_PER_CLASS, HARMONIZE, MAX_SIDE, SEED
    DATASET = Path(dataset_dir or PROJECT / "dataset").resolve()
    DATA = Path(prepared_dir or PROJECT / "prepared").resolve()
    OUT = Path(out_dir or PROJECT / "outputs").resolve()
    META, WORK = DATA / "_meta", OUT / ".cache"
    MAX_PER_CLASS, HARMONIZE, MAX_SIDE, SEED = max_per_class, harmonize, max_side, seed
    META.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
