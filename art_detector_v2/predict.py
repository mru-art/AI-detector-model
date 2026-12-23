"""Ask a trained model (classic or continual) about images:
    python predict.py outputs/cl/final_model.pth path/to/image_or_folder"""
import argparse
import io
from pathlib import Path

import torch
from PIL import Image

from data_pipeline.helpers import harmonize_bytes
from dataset import IMG_EXT, build_transform
from models import create_model

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("model")
ap.add_argument("images")


@torch.no_grad()
def main():
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.model, map_location="cpu", weights_only=True)
    cfg = ck["config"]
    model = create_model(len(ck["class_names"]), pretrained=False)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    crop = cfg["preprocess"] == "crop"
    tf = build_transform(cfg["preprocess"], cfg["image_size"], train=False, tta=crop)
    root = Path(a.images)
    paths = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT | {".webp"})
    for p in paths:
        data = p.read_bytes()
        if cfg.get("harmonize"):
            data = harmonize_bytes(data, cfg["harmonize"]["max_side"], cfg["harmonize"]["quality"])
        x = tf(Image.open(io.BytesIO(data)).convert("RGB"))
        x = x if x.ndim == 4 else x.unsqueeze(0)
        probs = torch.softmax(model(x.to(device)).float(), 1).mean(0).cpu()
        p_ai = float(probs[1]) if ck["task"] == "binary" else float(1 - probs[0])
        print(f"{p.name}: likely {'AI-generated' if p_ai >= 0.5 else 'human-made'} ({p_ai:.0%} AI)")


if __name__ == "__main__":
    main()
