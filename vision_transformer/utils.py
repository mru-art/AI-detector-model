import json
import os
import random
from dataclasses import asdict
from datetime import datetime

import numpy as np
import torch

from models import create_model


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # deterministic=True makes cuDNN much slower and gains nothing for a ViT; benchmark speeds up conv_proj
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def create_experiment_dirs(cfg):
    os.makedirs(cfg.save_dir, exist_ok=True)
    os.makedirs(cfg.tb_dir, exist_ok=True)


def save_json(obj, path):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        raise TypeError(type(o))
    with open(path, "w") as f:
        json.dump(obj, f, indent=4, default=conv)


def save_checkpoint(path, model, cfg, dataset, extra=None):
    """Self-contained checkpoint: weights + everything predict.py / evaluate.py need (incl. WHICH DOMAIN it was
    trained on). Only plain python types are stored besides the weights, so torch.load(weights_only=True) works."""
    ckpt = {
        "model": model.state_dict(),
        "domain": cfg.domain,
        "run_name": cfg.run_name,
        "created": datetime.now().isoformat(timespec="seconds"),
        "class_names": list(dataset.class_names),
        "source_names": list(dataset.source_names),
        "task": cfg.task,
        "config": asdict(cfg),
    }
    if extra:
        ckpt.update(extra)
    torch.save(ckpt, path)


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = create_model(len(ckpt["class_names"]), pretrained=False)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt
