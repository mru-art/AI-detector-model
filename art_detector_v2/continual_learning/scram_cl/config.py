"""All continual-learning settings."""
from dataclasses import dataclass


@dataclass
class CLConfig:
    # ---- fixed when the model is first created (stored in the state; later runs reuse the stored values)
    task: str = "binary"            # "binary": head stays human/AI. "multiclass": one new output per new label.
    image_size: int = 224
    preprocess: str = "crop"
    jpeg_prob: float = 0.3
    blur_prob: float = 0.1
    seed: int = 42

    # ---- training of one experience
    epochs_per_experience: int = 2
    head_epochs: int = 1            # first experience only: train the new head with the backbone frozen
    batch_size: int = 32
    num_workers: int = 2
    lr: float = 5e-5
    lr_head: float = 3e-4
    layer_decay: float = 0.8
    weight_decay: float = 0.05
    warmup_ratio: float = 0.05
    grad_clip: float = 1.0
    pretrained: bool = True

    # ---- against forgetting
    memory_per_experience: int = 600    # images kept for good from each experience (half human, half that label). 0 = off
    replay_per_epoch: int = 0           # old images mixed into every epoch. 0 = the WHOLE (growing) buffer
    kd_lambda: float = 0.0              # optional distillation on top of replay. 0 = plain replay
    kd_temperature: float = 2.0

    # ---- data per experience
    real_ratio: float = 1.0             # human images per AI image in an experience
    min_images: int = 20                # labels with fewer training images are not learned (yet)
    eval_per_experience: int = 400      # test images kept per experience (half human, half AI). 0 = all
    real_reservoir: int = 8000          # human images stored so later experiences need no old datasets

    final_tta: bool = True              # 5-crop averaging for the final report


FROZEN = ("task", "image_size", "preprocess", "jpeg_prob", "blur_prob", "seed")
