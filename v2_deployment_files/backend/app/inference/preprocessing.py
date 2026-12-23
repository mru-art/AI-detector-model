"""Image preparation, identical to training (notebook's `harmonize_bytes` + vision_transformer/dataset.py)."""

from __future__ import annotations

import io

import torch
import torchvision.transforms as T
from PIL import Image, ImageOps

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def harmonize(img: Image.Image, max_side: int = 512, quality: int = 95) -> Image.Image:
    """Shrink so the short side is at most `max_side`, then round-trip through JPEG.

    Training images went through this step so the model can't separate human from AI by file
    type or resolution. Uploads must get the same treatment or predictions drift.
    """
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    if min(w, h) > max_side:
        s = max_side / min(w, h)
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


class PadToMin:
    """Pad (black) images smaller than `size` so a crop is always possible."""

    def __init__(self, size: int):
        self.size = size

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w >= self.size and h >= self.size:
            return img
        nw, nh = max(w, self.size), max(h, self.size)
        canvas = Image.new("RGB", (nw, nh))
        canvas.paste(img, ((nw - w) // 2, (nh - h) // 2))
        return canvas


class FiveCropStack:
    """4 corners + centre, each normalised -> tensor [5, 3, H, W] (test-time augmentation)."""

    def __init__(self, size: int):
        self.crop = T.FiveCrop(size)
        self.norm = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])

    def __call__(self, img: Image.Image) -> torch.Tensor:
        return torch.stack([self.norm(c) for c in self.crop(img)])


def build_eval_transform(preprocess: str, size: int):
    """Evaluation transform. 'crop' models see native-resolution crops (5-crop TTA);
    'resize' models see the whole image squeezed to size x size."""
    norm = [T.ToTensor(), T.Normalize(MEAN, STD)]
    if preprocess == "crop":
        return T.Compose([PadToMin(size), FiveCropStack(size)])
    return T.Compose([
        T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC, antialias=True), *norm])
