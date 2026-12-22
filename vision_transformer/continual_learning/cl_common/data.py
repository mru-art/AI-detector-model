"""Data for continual learning.
Experience k = the source folders of one domain (datasets/<domain>/, see config.EXPERIENCES): human-drawn + AI, taken
straight from the dataset folder (nothing is copied). A source is written "<domain>/<folder>". Labels: 0 = human-drawn ('real...' folders), 1 = AI-generated."""
import os
import random

from PIL import Image
from torch.utils.data import DataLoader, Dataset

from cl_common import config as cfg
from dataset import IMG_EXT, build_transform, find_split_dir   # your existing code (transforms etc.)


def list_images(split, source):
    """All image paths of one source folder ("<domain>/<folder>") in one split (optionally capped by MAX_PER_SOURCE)."""
    domain, folder_name = source.split("/", 1)
    folder = os.path.join(find_split_dir(os.path.join(cfg.DATASETS_DIR, domain), split), folder_name)
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Missing folder '{folder}'. Every source folder of a domain used in EXPERIENCES must exist "
                                f"in train/, validation/ and test/ of that domain.")
    paths = sorted(os.path.join(root, f) for root, _d, files in os.walk(folder) for f in files
                   if os.path.splitext(f)[1].lower() in IMG_EXT)
    if cfg.MAX_PER_SOURCE > 0:
        paths = random.Random(cfg.SEED).sample(paths, min(cfg.MAX_PER_SOURCE, len(paths)))
    return paths


def get_items(split, sources):
    """List of (image_path, label, source_folder)."""
    return [(p, cfg.label_of(s), s) for s in sources for p in list_images(split, s)]


class ImageDataset(Dataset):
    """Returns (image_tensor, label). A corrupt image is replaced by a random one instead of crashing."""

    def __init__(self, items, train):
        self.items = items
        tta = (not train) and cfg.EVAL_TTA and cfg.PREPROCESS == "crop"      # 5 crops per image when testing
        self.transform = build_transform(cfg.PREPROCESS, cfg.IMAGE_SIZE, train, tta=tta,
                                         jpeg_prob=cfg.JPEG_PROB if train else 0.0,
                                         blur_prob=cfg.BLUR_PROB if train else 0.0)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        for _ in range(5):
            path, label, _source = self.items[i]
            try:
                with Image.open(path) as im:
                    return self.transform(im.convert("RGB")), label
            except Exception:
                print(f"[warn] unreadable image skipped: {path}")
                i = random.randrange(len(self.items))
        raise RuntimeError("Too many unreadable images")


def experience_dataset(k):
    """Training data of experience k (0-based)."""
    sources = cfg.sources_of(k)
    labels = {cfg.label_of(s) for s in sources}
    if labels != {0, 1}:
        raise ValueError(f"Experience '{cfg.experience_names()[k]}' needs at least one 'real...' folder AND one AI folder, "
                         f"got {sources}")
    return ImageDataset(get_items("train", sources), train=True)


def seen_test_dataset(k):
    """Evaluation data after experience k: every source of every experience learned so far."""
    return ImageDataset(get_items(cfg.EVAL_SPLIT, cfg.seen_sources(k)), train=False)


def make_loader(dataset, train):
    workers = cfg.NUM_WORKERS if train else max(0, cfg.NUM_WORKERS // 2)
    batch = cfg.BATCH_SIZE if train or not cfg.EVAL_TTA else max(1, cfg.BATCH_SIZE // 5)   # 5 crops per image
    kwargs = dict(batch_size=batch, shuffle=train, drop_last=train,
                  num_workers=workers, pin_memory=cfg.DEVICE == "cuda")
    if workers > 0:
        kwargs.update(persistent_workers=train, prefetch_factor=2)
    return DataLoader(dataset, **kwargs)
