"""CLASSIC training: all labels at once.   python train_classic.py

Reads dataset/, prepares it, trains with train.py, tests, and writes outputs/classic/<run>/best_model.pth.
Run the same command again after an interruption to resume."""
import argparse
import json
import os
import shutil
import subprocess
import sys

import torch

from data_pipeline import settings as S
from data_pipeline.helpers import sig_of
from data_pipeline.local import SPLITS, count, prepare, summary

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--dataset", default=None)
ap.add_argument("--task", choices=["binary", "multiclass"], default="binary")
ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--batch_size", type=int, default=32)
ap.add_argument("--num_workers", type=int, default=2)
ap.add_argument("--max_per_class", type=int, default=6000)
ap.add_argument("--no-pretrained", action="store_true", help="only for testing the code")


def main():
    a = ap.parse_args()
    S.configure(dataset_dir=a.dataset, max_per_class=a.max_per_class)
    sources = prepare()
    classes = summary()
    for c in list(classes):                      # train.py needs every label in all three splits
        if not all(count(s, c) for s in SPLITS):
            print(f"⚠️  '{c}' is too small to appear in all three splits; left out.")
            for s in SPLITS:
                if (S.DATA / s / c).is_dir():
                    shutil.move(str(S.DATA / s / c), str(S.DATA / "_excluded" / s / c))
            classes.remove(c)
            for src, held in sources:            # so the next run prepares it again
                if c in held:
                    (S.META / f"{src['key']}.sig").unlink(missing_ok=True)
    if "real" not in classes or len(classes) < 2:
        raise RuntimeError("Need human images (dataset/real) and at least one AI generator (dataset/ai).")

    sigs = sorted((s["key"], (S.META / f"{s['key']}.sig").read_text()) for s, _ in sources
                  if (S.META / f"{s['key']}.sig").exists())
    run_name = f"art_{a.task}_{sig_of(sigs, classes)}"
    runs = S.OUT / "classic"
    run = runs / run_name
    best = run / "best_model.pth"
    if (run / "test_metrics.json").exists() and best.exists():
        print("Already trained and tested:", run)
    else:
        cmd = [sys.executable, "train.py", "--datasets_dir", S.DATA.parent, "--domain", S.DATA.name,
               "--task", a.task, "--output_dir", runs, "--run_name", run_name, "--epochs_head", 1,
               "--epochs_fine", a.epochs, "--batch_size", a.batch_size, "--num_workers", a.num_workers,
               "--patience", 3, "--seed", S.SEED]
        if a.no_pretrained:
            cmd.append("--no-pretrained")
        if (run / "last.pth").exists():
            print("Resuming", run)
            cmd += ["--resume", run]
        subprocess.run(list(map(str, cmd)), cwd=S.PROJECT, check=True,
                       env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        shutil.move(str(run / f"{run_name}.pth"), str(best))

    ck = torch.load(best, map_location="cpu", weights_only=True)
    ck.setdefault("config", {})["harmonize"] = {"max_side": S.MAX_SIDE, "quality": S.JPEG_QUALITY}
    torch.save(ck, best)
    print(json.dumps(json.loads((run / "test_metrics.json").read_text())["real_vs_ai"], indent=2))
    print("\nModel:", best)


if __name__ == "__main__":
    main()
