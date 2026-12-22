"""All settings live here.

HOW TO TRAIN A DOMAIN
  1. Put the data in   <project>/datasets/<domain>/{train,validation,test}/<source folders>/
  2. Set DOMAIN below to that folder name (for example "oil_painting")
  3. python train.py

Every setting of the Config class can also be given on the command line for ONE run without touching this file,
e.g.  python train.py --domain sketch --batch_size 16 --epochs_fine 12
Priority (highest first):  command line  >  DOMAIN_OVERRIDES below  >  the defaults of the Config class below.
"""
import argparse
import os
import re
from dataclasses import dataclass, fields
from datetime import datetime

import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

HERE = os.path.dirname(os.path.abspath(__file__))        # .../ai_detector_project/vision_transformer
PROJECT_ROOT = os.path.dirname(HERE)                     # .../ai_detector_project

# =====================================================================================================================
# 1.  EDIT THIS:  which domain do you want to train?  (= the name of a folder inside DATASETS_DIR)
# =====================================================================================================================
DOMAIN = "oil_painting"

# The folder that holds one sub-folder per domain. It sits NEXT TO vision_transformer/ (outside of it).
# Data on another drive (lab computer)? Set it here, e.g. DATASETS_DIR = r"D:\datasets"  (or pass --datasets_dir)
DATASETS_DIR = os.path.join(PROJECT_ROOT, "datasets")

# =====================================================================================================================
# 2.  OPTIONAL:  settings that differ per domain. Only the fields you list change; everything else keeps its default.
#     Typical use: a huge domain gets a cap per source folder, a tiny domain gets more epochs.
#     (Any field of the Config class below can be used as a key.)
# =====================================================================================================================
DOMAIN_OVERRIDES = {
    # "oil_painting": {"max_per_class": 20000},
    # "anime":        {"epochs_fine": 15},
    # "sketch":       {"batch_size": 16, "max_per_class": 10000},
}

DOMAIN_NAME_RULE = r"[A-Za-z0-9][A-Za-z0-9_\-]*"         # letters, digits, "_" and "-" (it becomes part of file names)


@dataclass
class Config:
    # ---------------- data ----------------
    domain: str = DOMAIN                  # which folder of datasets/ to train on
    datasets_dir: str = DATASETS_DIR      # the folder that contains one sub-folder per domain
    # Inside datasets/<domain>/ : train/ validation/ test/, and inside each of them one folder per SOURCE.
    # A folder whose name starts with "real" (real_wikiart, real_anime, ...) holds human-drawn art, every other folder
    # (ai_sdxl, ai_stylebreeder, ...) holds AI art.
    # "binary":     real (human-drawn) vs AI-generated.  <- the art detector
    # "multiclass": one class per source folder; the real-vs-AI decision is derived from it and reported separately.
    task: str = "binary"
    # "crop":   train on random 224 crops of the ORIGINAL pixels (best for AI detection,
    #           resizing wipes out the generator fingerprints).
    # "resize": squash the whole image to 224x224 (faster to decode, usually less accurate).
    preprocess: str = "crop"
    image_size: int = 224
    max_per_class: int = 0          # 0 = use everything; caps EVERY source folder, e.g. 300 for a quick smoke test
    jpeg_prob: float = 0.3          # train-time re-compression (robustness + less format shortcut)
    blur_prob: float = 0.1

    # ---------------- loader ----------------
    batch_size: int = 32            # lower to 16 if you run out of GPU memory
    num_workers: int = min(4, os.cpu_count() or 2)   # each worker is a separate process that loads PyTorch;
                                                      # too many -> Windows error 1455 (paging file too small)

    # ---------------- training ----------------
    pretrained: bool = True
    epochs_head: int = 2            # phase 1: backbone frozen
    epochs_fine: int = 10           # phase 2: everything unfrozen (early stopping may end sooner)
    lr_head: float = 3e-4
    lr_fine: float = 5e-5           # LR of the top layer; lower layers get lr * layer_decay^depth
    layer_decay: float = 0.8
    weight_decay: float = 0.05
    warmup_ratio: float = 0.05
    label_smoothing: float = 0.1
    grad_clip: float = 1.0
    patience: int = 3               # early stopping on validation macro-F1
    seed: int = 42

    # ---------------- evaluation ----------------
    tta: bool = True                # 5-crop averaging for the FINAL test run only
    skip_test: bool = False         # don't run the test split after training

    # ---------------- bookkeeping ----------------
    output_dir: str = os.path.join(HERE, "runs")
    run_name: str = ""              # empty -> "<domain>_<YYYYMMDD_HHMMSS>"  (this is also the saved model's name)
    resume: str = ""                # path of a run folder to continue, e.g. runs/oil_painting_20261119_143012
    keep_last: bool = False         # keep last.pth (weights + optimizer, ~1 GB) after a run FINISHED normally

    def __post_init__(self):
        if not re.fullmatch(DOMAIN_NAME_RULE, self.domain or ""):
            raise ValueError(f"Invalid domain name '{self.domain}': use letters, digits, '_' or '-' only "
                             f"(it is the name of a folder inside {self.datasets_dir}).")
        if not self.run_name:
            self.run_name = f"{self.domain}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    # -------- derived paths --------
    @property
    def data_dir(self):
        """datasets/<domain>  - the folder that contains train/ validation/ test/"""
        return os.path.join(self.datasets_dir, self.domain)

    @property
    def save_dir(self):
        return os.path.join(self.output_dir, self.run_name)

    @property
    def best_path(self):
        """The finished model: runs/<domain>_<timestamp>/<domain>_<timestamp>.pth"""
        return os.path.join(self.save_dir, f"{self.run_name}.pth")

    @property
    def last_path(self):
        return os.path.join(self.save_dir, "last.pth")

    @property
    def tb_dir(self):
        return os.path.join(self.save_dir, "tensorboard_logs")


# ----------------------------------------------------------------------------- helpers for finding domains
def list_domains(datasets_dir=DATASETS_DIR):
    """Names of the sub-folders of datasets/ (every domain, ready or not)."""
    if not os.path.isdir(datasets_dir):
        return []
    return sorted(d.name for d in os.scandir(datasets_dir) if d.is_dir() and not d.name.startswith((".", "_")))


def get_config(argv=None, description="ViT detector: human-drawn vs AI-generated art, one model per domain"):
    # Step 1: find out which domain is meant, because the per-domain overrides must become the new defaults.
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument("--domain", default=DOMAIN)
    domain = pre.parse_known_args(argv)[0].domain

    names = {f.name for f in fields(Config)}
    overrides = DOMAIN_OVERRIDES.get(domain, {})
    unknown = set(overrides) - names
    if unknown:
        raise ValueError(f"DOMAIN_OVERRIDES['{domain}'] in config.py contains unknown setting(s) {sorted(unknown)}. "
                         f"Valid names: {sorted(names)}")
    defaults = {f.name: f.default for f in fields(Config)}
    defaults["domain"] = domain
    defaults.update(overrides)

    # Step 2: the real parser. Command-line values beat overrides, overrides beat the class defaults.
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    for f in fields(Config):
        if isinstance(f.default, bool):
            parser.add_argument(f"--{f.name}", action=argparse.BooleanOptionalAction, default=defaults[f.name])
        else:
            parser.add_argument(f"--{f.name}", type=type(f.default), default=defaults[f.name])
    cfg = Config(**vars(parser.parse_args(argv)))
    assert cfg.task in ("multiclass", "binary"), "--task must be multiclass or binary"
    assert cfg.preprocess in ("crop", "resize"), "--preprocess must be crop or resize"
    return cfg
