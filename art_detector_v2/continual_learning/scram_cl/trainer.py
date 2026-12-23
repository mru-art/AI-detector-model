"""Training of one experience: new images + replayed old ones, cross-entropy + distillation."""
import math
import random

import torch
import torch.nn.functional as F
from tqdm import tqdm

from models import layerwise_param_groups, set_head_only

from .data import Items, loader


def replay_sample(memory, n, rng):
    """n old images: half human, half AI, the AI half spread evenly over all learned labels."""
    if n >= sum(map(len, memory.values())):          # the whole buffer
        return [(label, p) for label, items in memory.items() for p in items]
    real = memory.get("real", [])
    ai = {k: list(v) for k, v in memory.items() if k != "real" and v}
    out = [("real", p) for p in rng.sample(real, min(n // 2, len(real)))]
    for items in ai.values():
        rng.shuffle(items)
    want, i = n - len(out), 0
    while want > 0 and any(i < len(v) for v in ai.values()):
        for label, items in ai.items():
            if want > 0 and i < len(items):
                out.append((label, items[i]))
                want -= 1
        i += 1
    return out


def train_experience(model, new_items, memory, target_of, teacher, cfg, frozen, device, first, name):
    """new_items: [(label, path)], memory: {label: [paths]}. -> number of images seen"""
    rng = random.Random(f"{frozen['seed']}:{name}")
    amp = device == "cuda"
    scaler = torch.amp.GradScaler(device, enabled=amp)
    stored = sum(map(len, memory.values()))
    n_replay = min(stored, max(len(new_items), cfg.replay_per_epoch)) if cfg.replay_per_epoch else stored
    if stored:
        print(f"  replay buffer: {stored} images, {n_replay} replayed per epoch")

    def epoch_loader():
        items = new_items + (replay_sample(memory, n_replay, rng) if n_replay else [])
        return loader(Items([(p, target_of(label)) for label, p in items], frozen, train=True),
                      cfg.batch_size, cfg.num_workers, True, device)

    stages = ([("head warm-up", cfg.head_epochs, True)] if first and cfg.head_epochs else []) + \
             [(name, cfg.epochs_per_experience, False)]
    seen = 0
    binary = frozen["task"] == "binary"
    for title, epochs, head_only in stages:
        if not epochs:
            continue
        set_head_only(model, head_only)
        if head_only:
            opt = torch.optim.AdamW(model.heads.parameters(), lr=cfg.lr_head, weight_decay=cfg.weight_decay)
        else:
            opt = torch.optim.AdamW(layerwise_param_groups(model, cfg.lr, cfg.layer_decay, cfg.weight_decay))
        params = [p for p in model.parameters() if p.requires_grad]
        first_loader = epoch_loader()
        total = epochs * len(first_loader)
        warm = max(1, int(total * cfg.warmup_ratio))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm
            else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
        for ep in range(epochs):
            data = first_loader if ep == 0 else epoch_loader()      # a fresh replay sample every epoch
            model.train()
            running, n = 0.0, 0
            for x, y, idx in tqdm(data, desc=f"{title} {ep + 1}/{epochs}", leave=False, mininterval=20):
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
                    out = model(x)
                    loss = F.cross_entropy(out, y)
                    # Distillation: keep the old model's answers. With a binary head it is only applied to
                    # the replayed old images: on a new generator the old model says "human", which is wrong.
                    keep = idx >= len(new_items) if binary else torch.ones_like(idx, dtype=torch.bool)
                    if teacher is not None and not head_only and keep.any():
                        keep = keep.to(device)
                        with torch.no_grad():
                            old = teacher(x[keep])
                        T, k = cfg.kd_temperature, old.shape[1]
                        loss = loss + cfg.kd_lambda * T * T * F.kl_div(
                            F.log_softmax(out[keep][:, :k].float() / T, 1), F.softmax(old.float() / T, 1),
                            reduction="batchmean") * keep.float().mean()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
                scaler.step(opt)
                scaler.update()
                sched.step()
                running += loss.item() * y.size(0)
                n += y.size(0)
            seen += n
            print(f"  {title} epoch {ep + 1}/{epochs}: loss {running / max(n, 1):.4f}  ({n} images)")
    set_head_only(model, False)
    return seen
