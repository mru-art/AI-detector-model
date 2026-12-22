"""REPLAY: keep a memory of images from finished experiences and mix them into every new experience.

 - after each experience we keep REPLAY_IMAGES_PER_EXPERIENCE images of it: half human-drawn, half AI
   (the AI half is shared equally between that experience's AI sources). Old experiences keep exactly the
   images they already had, so the memory simply grows by one quota with every new experience.
 - while training on a new experience, the old images are repeated until there are about as many of them as
   new images, so every batch is about half new data, half old data."""
import random
from collections import defaultdict

import torch.nn.functional as F
from torch.utils.data import ConcatDataset

from cl_common import config as cfg
from cl_common.data import ImageDataset, make_loader
from cl_common.trainer import Strategy


class Replay(Strategy):
    def __init__(self):
        self.memory = []                       # one list of (image_path, label, source) per finished experience
        self.rng = random.Random(cfg.SEED)

    def make_loader(self, dataset):
        if not self.memory:                    # first experience: nothing to replay yet
            return super().make_loader(dataset)
        old = ImageDataset([item for items in self.memory for item in items], train=True)
        copies = max(1, len(dataset) // len(old))          # repeat memory so it is about as big as the new data
        return make_loader(ConcatDataset([dataset] + [old] * copies), train=True)

    def loss(self, model, x, y):
        return F.cross_entropy(model(x), y)    # same loss as naive - the only change is WHICH images we train on

    def after_experience(self, model, dataset):
        half = cfg.REPLAY_IMAGES_PER_EXPERIENCE // 2
        real = [item for item in dataset.items if item[1] == 0]
        ai_by_source = defaultdict(list)
        for item in dataset.items:
            if item[1] == 1:
                ai_by_source[item[2]].append(item)

        keep = self.rng.sample(real, min(half, len(real)))                 # human-drawn half
        per_source = half // len(ai_by_source)
        for items in ai_by_source.values():                                # AI half: every AI source equally
            keep += self.rng.sample(items, min(per_source, len(items)))
        self.memory.append(keep)
        print(f"  replay memory: {sum(len(m) for m in self.memory)} images "
              f"({len(keep)} new, {len(self.memory)} experiences)")
