"""The detector network, exactly as trained in the Kaggle notebook (vision_transformer/models.py).

torchvision ViT-B/16 with the classifier replaced by a small MLP head.
"""

from __future__ import annotations

import torch.nn as nn
from torchvision.models import vit_b_16


def create_model(num_classes: int) -> nn.Module:
    # pretrained=False: the real weights come from the checkpoint, so no download is needed.
    model = vit_b_16(weights=None)
    in_features = model.heads.head.in_features
    model.heads.head = nn.Sequential(
        nn.Linear(in_features, 512), nn.GELU(), nn.Dropout(0.4),
        nn.Linear(512, 256), nn.GELU(), nn.Dropout(0.3),
        nn.Linear(256, num_classes),
    )
    return model
