"""Loads the notebook's checkpoint once and turns a PIL image into a prediction."""

from __future__ import annotations

import logging
import math
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from .model import create_model
from .preprocessing import build_eval_transform, harmonize

LOGGER = logging.getLogger(__name__)

PRETTY_NAMES = {
    "real": "Human-made",
    "ai_generated": "AI-generated",
    "dalle3": "DALL·E 3",
    "midjourney": "Midjourney",
    "sd21": "Stable Diffusion 2.1",
    "sd3": "Stable Diffusion 3",
    "sdxl": "Stable Diffusion XL",
    "nanobanana": "Nano Banana",
    "gpt_image_2": "GPT Image 2",
    "flux": "FLUX",
}


def pretty(name: str) -> str:
    return PRETTY_NAMES.get(name.lower(), name.replace("_", " ").title())


class ModelNotReady(RuntimeError):
    pass


class Detector:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.model: torch.nn.Module | None = None
        self.error: str | None = None
        self.meta: dict[str, Any] = {}

    # ------------------------------------------------------------------ loading
    def load(self, path: Path, device: str = "cpu", threads: int = 0) -> None:
        with self._lock:
            if self.model is not None:
                return
            try:
                if not path.is_file():
                    raise ModelNotReady(
                        f"Checkpoint not found at {path}. Copy best_model.pth from the Kaggle "
                        "notebook there, or set MODEL_PATH.")
                if threads > 0:
                    torch.set_num_threads(threads)
                ckpt = torch.load(path, map_location=device, weights_only=True)
                names = list(ckpt["class_names"])
                model = create_model(len(names))
                model.load_state_dict(ckpt["model"])
                model.to(device).eval()

                cfg = ckpt.get("config", {})
                self.model = model
                self.meta = {
                    "path": str(path),
                    "device": device,
                    "class_names": names,
                    "task": ckpt.get("task", "multiclass"),
                    "image_size": int(cfg.get("image_size", 224)),
                    "preprocess": cfg.get("preprocess", "crop"),
                    "harmonize": cfg.get("harmonize"),  # {"max_side":512,"quality":95} or None
                }
                self.error = None
                LOGGER.info("Model loaded: %s", {k: v for k, v in self.meta.items() if k != "path"})
            except Exception as exc:  # keep the API up so /ready can explain what's wrong
                self.error = str(exc)
                LOGGER.exception("Model failed to load")

    @property
    def ready(self) -> bool:
        return self.model is not None

    # ------------------------------------------------------------------ inference
    def predict(self, img: Image.Image) -> dict[str, Any]:
        if self.model is None:
            raise ModelNotReady(self.error or "The model is not loaded.")
        m = self.meta
        names: list[str] = m["class_names"]
        task: str = m["task"]
        size: int = m["image_size"]

        started = time.perf_counter()
        if m["harmonize"]:
            img = harmonize(img, **m["harmonize"])
        else:
            img = img.convert("RGB")

        x = build_eval_transform(m["preprocess"], size)(img)
        x = x if x.ndim == 4 else x.unsqueeze(0)

        with torch.inference_mode():
            logits = self.model(x.to(m["device"])).float()
        crop_probs = torch.softmax(logits, dim=1).cpu().numpy()  # [n_crops, n_classes]
        probs = crop_probs.mean(0)

        if task == "binary":  # class 0 = real, class 1 = AI
            real_idx = 0
            p_ai_each = crop_probs[:, 1]
            p_ai = float(probs[1])
            sources = [
                {"id": "real", "label": pretty("real"), "probability": 1 - p_ai, "is_real": True},
                {"id": "ai_generated", "label": pretty("ai_generated"), "probability": p_ai, "is_real": False},
            ]
        else:
            real_idx = next((i for i, n in enumerate(names) if n.lower() == "real"), 0)
            p_ai_each = 1.0 - crop_probs[:, real_idx]
            p_ai = float(1.0 - probs[real_idx])
            sources = [{"id": n, "label": pretty(n), "probability": float(probs[i]), "is_real": i == real_idx}
                       for i, n in enumerate(names)]
        sources.sort(key=lambda s: -s["probability"])

        is_ai = p_ai >= 0.5
        confidence = max(p_ai, 1 - p_ai)
        agree = int(((p_ai_each >= 0.5) == is_ai).sum())
        total = int(len(p_ai_each))
        entropy = float(-(probs * np.log(np.clip(probs, 1e-12, 1))).sum() / math.log(len(probs)))

        generator = None
        if is_ai and task != "binary":
            generator = next((s["label"] for s in sources if not s["is_real"]), None)

        notes: list[str] = []
        if confidence < 0.7:
            notes.append("This is close to a coin flip, so treat the verdict with caution.")
        if total > 1 and agree < total:
            notes.append(f"Different parts of the image disagree ({agree} of {total} crops back the verdict).")
        if min(img.size) < size:
            notes.append(f"The image is smaller than {size}px, so the model had little detail to work with.")

        return {
            "prediction": "AI" if is_ai else "REAL",
            "ai_probability": p_ai,
            "real_probability": 1 - p_ai,
            "confidence": confidence,
            "generator": generator,
            "sources": sources,
            "uncertainty": entropy,
            "crops": {"agree": agree, "total": total},
            "notes": notes,
            "inference_ms": int((time.perf_counter() - started) * 1000),
        }


detector = Detector()
