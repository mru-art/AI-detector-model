"""Continual learning for the S.C.R.A.M art detector: one experience per AI label, added whenever you like."""
import sys
from pathlib import Path

VIT_DIR = Path(__file__).resolve().parents[2]          # art_detector_v2/
if str(VIT_DIR) not in sys.path:
    sys.path.insert(0, str(VIT_DIR))                   # models.py, dataset.py, metrics.py, data_pipeline/ ...

from .config import CLConfig                           # noqa: E402
from .learner import ContinualLearner, add_generator   # noqa: E402

__all__ = ["CLConfig", "ContinualLearner", "add_generator"]
