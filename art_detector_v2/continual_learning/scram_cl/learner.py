"""The continual learner.  One experience = one AI label (with human images to compare against).

    learner = ContinualLearner(state_dir)
    learner.learn()                                  # every label in the prepared dataset that is new
    add_generator(learner, "flux3")                  # later: dataset/ai/flux3, old datasets not needed
    learner.report()
"""
import copy
import time
from dataclasses import asdict
from pathlib import Path

import torch

from data_pipeline import settings as S
from data_pipeline.local import prepare
from models import create_model
from utils import set_seed

from . import evaluation
from .config import FROZEN, CLConfig
from .data import by_name, files_in, least_used, stable_order
from .model import class_names, grow_head, load_model, save_model
from .state import Store
from .trainer import train_experience


class ContinualLearner:
    def __init__(self, state_dir, cfg=None, device=None):
        """Call after kaggle_data.settings.configure(). A saved state wins over cfg/settings for the frozen values."""
        self.cfg = cfg or CLConfig()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.store = Store(state_dir, S.WORK / "cl_unpacked")
        d = self.store.data
        if d["frozen"]:
            S.HARMONIZE, S.MAX_SIDE, S.SEED = (d["data_settings"][k] for k in ("harmonize", "max_side", "data_seed"))
            changed = [k for k in FROZEN if getattr(self.cfg, k) != d["frozen"][k]]
            if changed:
                print(f"Using the values the model was created with for: {changed}")
        else:
            if self.cfg.task not in ("binary", "multiclass"):
                raise ValueError("task must be 'binary' or 'multiclass'")
            d["frozen"] = {k: v for k, v in asdict(self.cfg).items() if k in FROZEN}
            d["data_settings"] = {"harmonize": S.HARMONIZE, "max_side": S.MAX_SIDE, "quality": S.JPEG_QUALITY,
                                  "data_seed": S.SEED}
        self.frozen = d["frozen"]
        self.model = None
        set_seed(self.frozen["seed"])
        if self.store.labels:
            print(f"Loaded state: {len(self.store.labels)} experiences learned: {', '.join(self.store.labels)}")

    # ------------------------------------------------------------------ what is there to learn
    def pending(self, only=None):
        """AI labels in dataset/train/ that are not learned yet and have enough images, in learning order."""
        train = S.DATA / "train"
        found = sorted(p.name for p in train.iterdir() if p.is_dir() and p.name != "real") if train.is_dir() else []
        if only is not None:
            found = [x for x in only if x in found]
        out = []
        for label in found:
            if label in self.store.labels:
                continue
            n, t = len(files_in(train / label)), len(files_in(S.DATA / "test" / label))
            if n < self.cfg.min_images or t == 0:
                print(f"⚠️  '{label}': {n} training / {t} test images - too few, not learned "
                      f"(needs {self.cfg.min_images}; lower min_images to force it)")
                continue
            out.append(label)
        return out

    # ------------------------------------------------------------------ learning
    def learn(self, labels=None, order=(), deadline=None):
        """Learn every pending label. order: labels to learn first. deadline: time.time() to stop before."""
        todo = self.pending(labels)
        todo.sort(key=lambda x: order.index(x) if x in order else len(order))
        if not todo:
            print("Nothing new to learn.")
        for i, label in enumerate(todo):
            last = self.store.data["experiences"][-1] if self.store.labels else None
            if deadline and last:
                need = last["seconds"] * 1.25
                if time.time() + need > deadline:
                    print(f"\n⏱  Stopping before the session limit. Learned so far is saved. Still to do: {todo[i:]}\n"
                          "   Run the same command again to continue.")
                    break
            self.add_experience(label)
        self.save_reservoir()
        return self.store.labels

    def _real_pools(self):
        """Human images that can be used now: the prepared dataset plus the reservoir saved in the state."""
        saved = self.store.unpack("real_reservoir.zip")
        return {split: list(by_name(files_in(S.DATA / split / "real"), saved.get(split, [])).values())
                for split in ("train", "test")}

    def add_experience(self, label):
        cfg, d = self.cfg, self.store.data
        t0 = time.time()
        k = len(self.store.labels) + 1
        eid = f"E{k:03d}_{label}"
        ai = files_in(S.DATA / "train" / label)
        ai_test = files_in(S.DATA / "test" / label)
        pools = self._real_pools()
        if not pools["train"] or not pools["test"]:
            raise RuntimeError("No human-made images available. Include at least one human dataset for the first run.")
        seed = self.frozen["seed"]
        real = least_used(pools["train"], max(1, round(len(ai) * cfg.real_ratio)), d["real_use"], seed)
        half = cfg.eval_per_experience // 2 or len(ai_test)
        ai_eval = stable_order(ai_test, seed)[:half]
        real_eval = least_used(pools["test"], len(ai_eval), d["real_use"], seed)
        print(f"\n=== Experience {k}: '{label}'  ({len(ai)} AI + {len(real)} human training images) ===")

        labels = self.store.labels + [label]
        n_out = len(class_names(self.frozen["task"], labels))
        teacher = None
        if k == 1:
            self.model = create_model(n_out, pretrained=cfg.pretrained).to(self.device)
        else:
            if self.model is None:
                self.model = load_model(self.store.root, self.store.labels, self.device)
            if cfg.kd_lambda > 0:
                teacher = copy.deepcopy(self.model).eval().requires_grad_(False)
            grow_head(self.model, n_out)

        memory = {}
        for e in d["experiences"]:
            for folder, paths in self.store.unpack(f"memory/{e['id']}.zip").items():
                memory.setdefault(folder, []).extend(paths)
        memory = {name: list(by_name(paths).values()) for name, paths in memory.items()}

        def target_of(name):
            if name == "real":
                return 0
            return 1 if self.frozen["task"] == "binary" else labels.index(name) + 1

        try:
            train_experience(self.model, [(label, p) for p in ai] + [("real", p) for p in real], memory, target_of,
                             teacher, cfg, self.frozen, self.device, k == 1, label)
        except BaseException:
            self.model = None          # half-trained: reload the saved one next time
            raise

        keep = cfg.memory_per_experience // 2
        self.store.pack(f"memory/{eid}.zip", {"real": stable_order(real, seed + 1)[:keep],
                                              label: stable_order(ai, seed + 1)[:keep]})
        self.store.pack(f"eval/{eid}.zip", {"real": real_eval, label: ai_eval})

        eval_sets = [self.store.unpack(f"eval/{e['id']}.zip") for e in d["experiences"]]
        eval_sets.append(self.store.unpack(f"eval/{eid}.zip"))
        result, _ = evaluation.evaluate(self.model, eval_sets, labels, cfg, self.frozen, self.device)
        for p in real + real_eval:
            d["real_use"][Path(p).name] = d["real_use"].get(Path(p).name, 0) + 1
        d["history"].append(result)
        d["experiences"].append({"id": eid, "label": label, "train_images": len(ai) + len(real),
                                 "seconds": time.time() - t0})
        save_model(self.store.root, self.model, self.frozen, d["data_settings"], labels)
        self.store.save()
        if not (self.store.root / "real_reservoir.zip").exists():
            self.save_reservoir()                       # early, in case the session dies before the end
        f = evaluation.forgetting(d["history"], k - 1, "acc")
        print(f"  -> saved. average accuracy {result['avg_acc']:.1%} | this label detected {result['ai_recall'][label]:.1%} "
              f"| human kept human {result['real_recall']:.1%}" + (f" | forgetting {f * 100:.1f} points" if f is not None else "")
              + f" | {time.time() - t0:.0f}s")

    def save_reservoir(self):
        """Keep a sample of human images in the state, so later experiences don't need the old datasets."""
        if not any(files_in(S.DATA / "train" / "real")) and not any(files_in(S.DATA / "test" / "real")):
            return
        pools = self._real_pools()
        n = {"train": self.cfg.real_reservoir, "test": max(1, self.cfg.real_reservoir // 8)}
        self.store.pack("real_reservoir.zip",
                        {s: stable_order(pools[s], self.frozen["seed"] + 2)[:n[s]] for s in pools})
        print(f"Human-image reservoir saved ({min(len(pools['train']), n['train'])} training images).")

    # ------------------------------------------------------------------ results
    def report(self):
        """Final test of the current model on every experience (5-crop), tables and plots into the state folder."""
        d = self.store.data
        if not d["experiences"]:
            raise RuntimeError("Nothing learned yet.")
        if self.model is None:
            self.model = load_model(self.store.root, self.store.labels, self.device)
        eval_sets = [self.store.unpack(f"eval/{e['id']}.zip") for e in d["experiences"]]
        final, raw = evaluation.evaluate(self.model, eval_sets, self.store.labels, self.cfg, self.frozen,
                                         self.device, tta=self.cfg.final_tta)
        summary = evaluation.write_report(self.store.root, d["history"], raw, self.store.labels, self.frozen["task"])
        print(f"\nFinal test (all experiences{', 5 crops' if self.cfg.final_tta else ''}): accuracy {final['accuracy']:.1%} "
              f"| ROC-AUC {final['roc_auc']:.3f} | human kept human {final['real_recall']:.1%}")
        return summary


def add_generator(learner, folder):
    """Prepare one folder of dataset/ and learn its new label(s) as new experiences.   add_generator(learner, "flux3")"""
    found = sorted({c for _, held in prepare(only=[folder]) for c in held if c != "real"})
    known = [c for c in found if c in learner.store.labels]
    if known:
        print(f"Already learned: {known}. For newer images of the same generator use a new folder name, "
              f"e.g. {known[0][3:]}_v2.")
    if not found:
        print("Only human-made images here: they join the stored pool used by the next experiences.")
    learner.learn(labels=found)
    return learner.store.labels
