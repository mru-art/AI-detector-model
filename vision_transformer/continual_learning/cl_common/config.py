"""Every setting for the continual-learning (CL) experiments lives in this one file.
There are no command-line options: to change something, edit it here.

CL = ONE model that learns the art domains one after another (an alternative to the per-domain models of the main
code, where every domain gets its own model and nothing can be forgotten). Each EXPERIENCE is one domain folder of
datasets/ (the same folders the per-domain training uses)."""
import os

import torch

from config import DATASETS_DIR                  # the datasets/ folder (set in vision_transformer/config.py)
from dataset import DatasetError, find_split_dir
from labels import is_real_source

# ------------------------------------------------------------------ data
# The experiences = domain folders of datasets/, in the order they are learned. To add a new domain later: put its
# folder into datasets/ and APPEND its name here (never reorder or remove the old ones), then run add_experience.py.
# The source folders of a domain (real_..., ai_...) are discovered automatically from datasets/<domain>/train/.
EXPERIENCE_DOMAINS = ["paintings", "anime"]


def _sources_of_domain(domain):
    """["<domain>/real_xxx", "<domain>/ai_yyy", ...] - the source folders found in datasets/<domain>/train/."""
    try:
        train_dir = find_split_dir(os.path.join(DATASETS_DIR, domain), "train")
    except DatasetError as e:
        raise SystemExit(f"\nContinual learning: experience '{domain}' (EXPERIENCE_DOMAINS in cl_common/config.py) "
                         f"has no usable folder in {DATASETS_DIR}.\n{e}")
    return [f"{domain}/{d.name}" for d in sorted(os.scandir(train_dir), key=lambda e: e.name) if d.is_dir()]


EXPERIENCES = {domain: _sources_of_domain(domain) for domain in EXPERIENCE_DOMAINS}

NUM_CLASSES = 2                              # the head never grows: 0 = real (human-drawn), 1 = AI-generated
CLASS_NAMES = ["real", "ai_generated"]


def label_of(source):
    """0 = human-drawn (folder starts with 'real'), 1 = AI-generated."""
    return 0 if is_real_source(source) else 1


def experience_names():
    return list(EXPERIENCES)


def sources_of(k):
    """Source folders of experience k (0-based)."""
    return EXPERIENCES[experience_names()[k]]


def seen_sources(k):
    """All source folders of experiences 0..k, in order of first appearance (no duplicates)."""
    out = []
    for j in range(k + 1):
        out += [s for s in sources_of(j) if s not in out]
    return out


# Quick smoke test: set this to e.g. 200 to use only 200 images per source folder (0 = use everything).
# Smoke-test results go to a different folder ("results_smoke"), so they never mix with real ones.
MAX_PER_SOURCE = 0

# ------------------------------------------------------------------ images (same as your base model)
PRETRAINED = True        # False = random start instead of the ImageNet weights (only for offline smoke tests)
PREPROCESS = "crop"      # random 224 crops of the original pixels (keeps the generator fingerprints)
IMAGE_SIZE = 224
JPEG_PROB = 0.3
BLUR_PROB = 0.1

# ------------------------------------------------------------------ training (identical for every method -> fair comparison)
BATCH_SIZE = 32          # lower to 16 if the GPU runs out of memory
NUM_WORKERS = min(4, os.cpu_count() or 2)   # lower to 2 if Windows says "paging file too small" (error 1455)
HEAD_EPOCHS = 1          # experience 1 only: first train just the new head (backbone frozen)
EPOCHS_PER_EXPERIENCE = 3
LR_HEAD = 3e-4
LR = 5e-5                # top layer; lower layers get LR * LAYER_DECAY ** depth
LAYER_DECAY = 0.8
WEIGHT_DECAY = 0.05
WARMUP_RATIO = 0.05
GRAD_CLIP = 1.0
SEED = 42

# ------------------------------------------------------------------ the CL methods
REPLAY_IMAGES_PER_EXPERIENCE = 10000   # every finished experience keeps this many images for good:
                                       # half human-drawn, half AI (shared equally between its AI sources).
                                       # The memory grows by this much with each new experience. An experience
                                       # with fewer images keeps all of them.
EWC_LAMBDA = 10.0           # how strongly EWC protects old weights (try 1 / 10 / 100; see README)
EWC_FISHER_SAMPLES = 1000   # images used to measure which weights are important
KD_LAMBDA = 2.0             # weight of the distillation loss
KD_TEMPERATURE = 2.0

# ------------------------------------------------------------------ evaluation / output
EVAL_SPLIT = "test"         # use "validation" while you are tuning the numbers above, "test" for final results
EVAL_TTA = True             # test with 5 crops per image (4 corners + centre) and average them; same for every method
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results_smoke" if MAX_PER_SOURCE else "results")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
