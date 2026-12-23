"""Images of one experience, taken from the folder structure the pipeline builds: dataset/<split>/<label>/."""
import hashlib
import random
from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader, Dataset

from dataset import IMG_EXT, build_transform


def files_in(folder):
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(str(p) for p in folder.iterdir() if p.suffix.lower() in IMG_EXT | {".webp"})


def by_name(*lists):
    """Merge path lists; the same file name (= same source image) only once."""
    out = {}
    for paths in lists:
        for p in paths:
            out.setdefault(Path(p).name, p)
    return out


def stable_order(paths, seed):
    return sorted(paths, key=lambda p: hashlib.sha1(f"{seed}:{Path(p).name}".encode()).hexdigest())


def least_used(pool, n, use, seed):
    """n images from the pool, the ones used in the fewest experiences first (so new human datasets get used)."""
    chosen = sorted(stable_order(pool, seed), key=lambda p: use.get(Path(p).name, 0))[:n]
    return chosen


class Items(Dataset):
    """[(path, target)] -> (image, target, index). tta=True gives 5 crops per image."""

    def __init__(self, items, cfg, train, tta=False):
        self.items = items
        self.transform = build_transform(cfg["preprocess"], cfg["image_size"], train, tta=tta,
                                         jpeg_prob=cfg["jpeg_prob"] if train else 0.0,
                                         blur_prob=cfg["blur_prob"] if train else 0.0)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        for _ in range(5):
            path, target = self.items[i]
            try:
                with Image.open(path) as im:
                    return self.transform(im.convert("RGB")), target, i
            except Exception:
                print(f"[warn] unreadable image skipped: {path}")
                i = random.randrange(len(self.items))
        raise RuntimeError("Too many unreadable images")


def loader(dataset, batch_size, num_workers, train, device):
    return DataLoader(dataset, batch_size=batch_size, shuffle=train, drop_last=train and len(dataset) > batch_size,
                      num_workers=num_workers, pin_memory=device == "cuda")
