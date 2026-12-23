"""Evaluate a saved model on the test (or validation) split of a domain.

    python evaluate.py --domain oil_painting                      newest oil_painting model on oil_painting/test
    python evaluate.py --domain oil_painting --choice best        the oil_painting model with the best recorded macro-F1
    python evaluate.py --model runs/<run>/<run>.pth               a specific model file
    python evaluate.py --domain oil_painting --on sketch          CROSS-DOMAIN test: oil_painting model on sketch/test
    python evaluate.py ... --split validation --datasets_dir D:\\datasets

Results are written next to the model, inside its run folder (test_metrics.json, test_confusion_matrix.png, ...).
A cross-domain test is saved with its own names (test_on_sketch_*) and never overwrites the normal test files."""
import argparse
import os
from dataclasses import fields

import torch

from config import Config, DEVICE
from dataset import DatasetError, make_loader
from engine import full_evaluation
from model_registry import resolve_model
from utils import load_checkpoint, save_json
from visualize import save_binary_roc, save_confusion_matrix, save_roc_curve


def run_test(model, cfg, device, out_dir, prefix="test", split="test"):
    amp = device.type == "cuda"
    tta = cfg.tta and cfg.preprocess == "crop"
    ds, loader = make_loader(cfg, split, train=False, tta=tta)
    print(f"\n{split.upper()} images: {len(ds)} | domain: {cfg.domain} | TTA(5-crop): {tta}")
    r = full_evaluation(model, loader, cfg, device, amp, desc="Testing")

    print(f"\n=== RESULTS on '{cfg.domain}' / {split} ({cfg.task}) ===")
    print(r["report"])
    print({k: round(float(v), 4) for k, v in r["metrics"].items()})
    b = r["binary"]
    print("\n=== REAL vs AI-GENERATED ===")
    print({k: round(float(v), 4) for k, v in b.items() if k != "per_source_accuracy"})
    print("per-source accuracy (real = correctly called real, generators = correctly called AI):")
    for name, v in b["per_source_accuracy"].items():
        print(f"  {name:28s} {v:.4f}")

    os.makedirs(out_dir, exist_ok=True)
    save_json({"domain": cfg.domain, "split": split, "test_loss": r["loss"], "classification": r["metrics"],
               "real_vs_ai": b}, os.path.join(out_dir, f"{prefix}_metrics.json"))
    with open(os.path.join(out_dir, f"{prefix}_classification_report.txt"), "w") as f:
        f.write(r["report"])
    save_confusion_matrix(r["cm"], ds.class_names, os.path.join(out_dir, f"{prefix}_confusion_matrix.png"))
    save_roc_curve(r["labels"], r["probs"], ds.class_names, os.path.join(out_dir, f"{prefix}_roc_curve.png"))
    save_binary_roc(r["is_ai"], r["ai_score"], os.path.join(out_dir, f"{prefix}_real_vs_ai_roc.png"))
    print(f"\nSaved results to {out_dir}  (files start with '{prefix}_')")
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=None, help="path to a saved model (.pth)")
    p.add_argument("--domain", default=None, help="use the newest (or --choice best) saved model of this domain")
    p.add_argument("--choice", choices=["latest", "best"], default="latest")
    p.add_argument("--on", default=None, help="domain whose data is used for the test (default: the model's own domain)")
    p.add_argument("--split", choices=["test", "validation"], default="test")
    p.add_argument("--datasets_dir", default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=None)
    p.add_argument("--tta", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--max_per_class", type=int, default=0)
    a = p.parse_args()

    device = torch.device(DEVICE)
    try:
        model_path, why = resolve_model(a.model, a.domain, a.choice)
        model, ckpt = load_checkpoint(model_path, device)
        known = {f.name for f in fields(Config)}
        cfg = Config(**{k: v for k, v in ckpt["config"].items() if k in known})
        model_domain = ckpt.get("domain")
        test_domain = a.on or model_domain
        if not test_domain:
            raise SystemExit("This model does not store a domain (continual-learning model): add --on <domain>.")
        cfg.domain, cfg.task = test_domain, ckpt["task"]
        if test_domain != model_domain and ckpt["task"] != "binary":
            raise SystemExit("Cross-domain testing needs a 'binary' model (a multiclass model has one class per source folder).")
        if a.datasets_dir:
            cfg.datasets_dir = a.datasets_dir
        if a.batch_size:
            cfg.batch_size = a.batch_size
        if a.num_workers is not None:
            cfg.num_workers = a.num_workers
        cfg.tta, cfg.max_per_class = a.tta, a.max_per_class

        split = "val" if a.split == "validation" else "test"
        prefix = "test" if (test_domain == model_domain and split == "test") else \
            f"{a.split}_on_{test_domain}" if test_domain != model_domain else "validation"
        print(f"Model: {model_path}  ({why})\nModel trained on: {model_domain} | tested on: {test_domain}")
        run_test(model, cfg, device, os.path.dirname(os.path.abspath(model_path)), prefix=prefix, split=split)
    except (DatasetError, LookupError) as e:
        raise SystemExit(f"\n{e}")


if __name__ == "__main__":
    main()
