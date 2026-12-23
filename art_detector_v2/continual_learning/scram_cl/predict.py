"""Ask the current model about images, preparing them exactly like the training images."""
import io
from pathlib import Path

import torch
from PIL import Image

from dataset import IMG_EXT, build_transform
from data_pipeline.helpers import harmonize_bytes

from .model import load_model


@torch.no_grad()
def predict_folder(learner, folder):
    """-> [(path, probability of AI, most likely label or None)]"""
    exts = IMG_EXT | {".webp"}
    paths = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in exts) if Path(folder).is_dir() else []
    if not paths:
        return []
    model = learner.model or load_model(learner.store.root, learner.store.labels, learner.device)
    model.eval()
    frozen, settings = learner.frozen, learner.store.data["data_settings"]
    crop = frozen["preprocess"] == "crop"
    tf = build_transform(frozen["preprocess"], frozen["image_size"], train=False, tta=crop)
    out = []
    for p in paths:
        data = p.read_bytes()
        if settings["harmonize"]:
            data = harmonize_bytes(data, settings["max_side"], settings["quality"])
        x = tf(Image.open(io.BytesIO(data)).convert("RGB"))
        x = x if x.ndim == 4 else x.unsqueeze(0)
        probs = torch.softmax(model(x.to(learner.device)).float(), 1).mean(0).cpu()
        if frozen["task"] == "binary":
            out.append((p, float(probs[1]), None))
        else:
            out.append((p, float(1 - probs[0]), learner.store.labels[int(probs[1:].argmax())]))
    return out
