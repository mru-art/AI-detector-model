"""The project's ViT-B/16 (models.py), with a head that can grow, and safe saving/loading."""
import os
import shutil
from datetime import datetime

import torch
import torch.nn as nn

from models import create_model


def grow_head(model, n_classes):
    """Add output neurons; the rows already learned are kept unchanged."""
    old = model.heads.head[-1]
    if n_classes <= old.out_features:
        return model
    new = nn.Linear(old.in_features, n_classes).to(old.weight.device)
    with torch.no_grad():
        new.weight[:old.out_features] = old.weight
        new.bias[:old.out_features] = old.bias
    model.heads.head[-1] = new
    return model


def class_names(task, labels):
    return ["real", "ai_generated"] if task == "binary" else ["real"] + list(labels)


def save_model(folder, model, frozen, data_settings, labels):
    """final_model.pth has the same layout as the project's other models, so the S.C.R.A.M backend loads it."""
    path, tmp = folder / "final_model.pth", folder / "final_model.tmp"
    config = {"preprocess": frozen["preprocess"], "image_size": frozen["image_size"]}
    if data_settings.get("harmonize"):
        config["harmonize"] = {"max_side": data_settings["max_side"], "quality": data_settings["quality"]}
    torch.save({"model": model.state_dict(), "class_names": class_names(frozen["task"], labels),
                "source_names": ["real"] + list(labels), "task": frozen["task"], "domain": "continual_scram",
                "config": config, "experiences": list(labels),
                "created": datetime.now().isoformat(timespec="seconds")}, tmp)
    if path.exists():
        shutil.copy2(path, folder / "previous_model.pth")
    os.replace(tmp, path)


def load_model(folder, labels, device):
    """The model that matches the saved state (the previous file if a run died between two writes)."""
    for name in ("final_model.pth", "previous_model.pth"):
        path = folder / name
        if not path.exists():
            continue
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if ck["experiences"] == list(labels):
            model = create_model(len(ck["class_names"]), pretrained=False)
            model.load_state_dict(ck["model"])
            return model.to(device)
    raise RuntimeError(f"No model in {folder} matches the learned labels {labels}. Is the state folder complete?")
