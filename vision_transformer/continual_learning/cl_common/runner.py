"""Two entry points used by every method:

  run_experiment(strategy, name)   learn ALL experiences from scratch (E1, E2, ...), save everything
  add_experience(strategy, name)   take the saved model, learn the experiences that are new in config.py
                                   (e.g. a new art domain) and update the saved model + tables

Everything is saved to results/<name>/."""
import json
import os

import torch

from cl_common import config as cfg
from cl_common.data import experience_dataset
from cl_common.evaluation import (average_incremental_accuracy, backward_transfer, evaluate_seen, forgetting,
                                  format_final_report, print_experience_line, print_table)
from cl_common.trainer import train_stage
from models import create_model          # your existing ViT-B/16 + 512 -> 256 -> classes head
from utils import set_seed
from visualize import save_binary_roc, save_confusion_matrix


class CLError(Exception):
    """A problem the user can fix (shown as a plain message, no traceback)."""


# ----------------------------------------------------------------------------- one experience
def learn_experience(model, strategy, k, history):
    """Train on experience k, let the strategy remember, then test on everything seen so far."""
    assert len(history) == k, "history must contain exactly the experiences before this one"
    ename = cfg.experience_names()[k]
    print(f"\n=== Experience {k + 1}/{len(cfg.EXPERIENCES)}: '{ename}'  {cfg.sources_of(k)} ===")
    data = experience_dataset(k)
    print(f"  {len(data)} training images")
    if k == 0:     # very first experience: warm up the brand-new head before touching the backbone
        train_stage(model, strategy.make_loader(data), strategy, cfg.HEAD_EPOCHS, True, "head warm-up")
    train_stage(model, strategy.make_loader(data), strategy, cfg.EPOCHS_PER_EXPERIENCE, False, f"E{k + 1}")

    strategy.after_experience(model, data)      # replay: fill memory | EWC: measure importance | KD: copy teacher
    history.append(evaluate_seen(model, k))
    print_experience_line(history[-1], k)


# ----------------------------------------------------------------------------- saving
def save_results(name, model, history):
    out_dir = os.path.join(cfg.RESULTS_DIR, name)
    os.makedirs(out_dir, exist_ok=True)
    last = len(history) - 1
    enames = cfg.experience_names()[:len(history)]
    acc_matrix = [h["acc"] for h in history]

    report = [print_table("\nAccuracy per experience (domain) after each experience", history, "acc", enames),
              print_table("\nAccuracy per source folder (real folders: called real | AI folders: called AI)",
                          history, "acc_source", cfg.seen_sources(last))]
    c, b = history[last]["detailed"]["classification"], history[last]["detailed"]["real_vs_ai"]
    summary = {
        "final_avg_acc": history[last]["avg_acc"],                     # mean accuracy over experiences
        "final_accuracy": c["accuracy"], "final_balanced_accuracy": c["balanced_accuracy"],
        "final_macro_f1": c["macro_f1"], "final_weighted_f1": c["f1"],
        "final_mcc": c["mcc"], "final_kappa": c["kappa"], "final_roc_auc": c["roc_auc"],
        "final_log_loss": c["log_loss"], "final_ece": c["ece"],
        "final_ai_precision": b["precision_ai"], "final_ai_recall": b["recall_ai"], "final_real_recall": b["real_recall"],
        "final_ai_f1": b["f1_ai"], "final_avg_precision": b.get("avg_precision"), "final_eer": b.get("eer"),
        "avg_incremental_acc": average_incremental_accuracy([h["avg_acc"] for h in history]),
        "final_forgetting": forgetting(acc_matrix, last),
        "final_backward_transfer": backward_transfer(acc_matrix, last),
    }
    print("\nSUMMARY:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary.items()})

    metrics = {"method": name, "experiences": {n: cfg.EXPERIENCES[n] for n in enames}, "summary": summary,
               "acc": acc_matrix, "acc_source": [h["acc_source"] for h in history],
               "avg_acc": [h["avg_acc"] for h in history],
               "forgetting": [forgetting(acc_matrix, t) for t in range(len(history))],
               "detailed": [h["detailed"] for h in history]}
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    with open(os.path.join(out_dir, "tables.txt"), "w") as f:
        f.write("\n".join(report) + f"\n\nSUMMARY: {summary}\n")
    with open(os.path.join(out_dir, "final_report.txt"), "w") as f:
        f.write(format_final_report(history[last], summary) + "\n")

    h = history[last]                                  # plots of the final model (everything seen so far)
    save_confusion_matrix(h["cm"], h["names"], os.path.join(out_dir, "confusion_matrix_final.png"))
    save_binary_roc(h["is_ai"], h["ai_score"], os.path.join(out_dir, "roc_real_vs_ai_final.png"))

    ckpt_path = os.path.join(out_dir, "final_model.pth")
    if os.path.exists(ckpt_path):                      # keep exactly one step of undo
        os.replace(ckpt_path, os.path.join(out_dir, "previous_model.pth"))
    torch.save({"model": model.state_dict(), "class_names": list(cfg.CLASS_NAMES), "domain": f"continual_{name}",
                "source_names": cfg.seen_sources(last), "task": "binary",
                "config": {"preprocess": cfg.PREPROCESS, "image_size": cfg.IMAGE_SIZE},
                "experiences": {n: cfg.EXPERIENCES[n] for n in enames}}, ckpt_path)
    print(f"\nSaved results to {out_dir}")
    return metrics


# ----------------------------------------------------------------------------- 1) from scratch
def run_experiment(strategy, name):
    set_seed(cfg.SEED)
    device = torch.device(cfg.DEVICE)
    print(f"\n########## {name.upper()} | device: {device} ##########")
    if device.type == "cpu":
        print("WARNING: no CUDA GPU found -> ViT-B/16 on CPU is extremely slow.")

    model = create_model(cfg.NUM_CLASSES, pretrained=cfg.PRETRAINED).to(device)
    history = []       # one entry per experience: all metrics on everything seen so far
    for k in range(len(cfg.EXPERIENCES)):
        learn_experience(model, strategy, k, history)
    return save_results(name, model, history)


# ----------------------------------------------------------------------------- 2) add new experience(s)
def add_experience(strategy, name):
    set_seed(cfg.SEED)
    device = torch.device(cfg.DEVICE)
    out_dir = os.path.join(cfg.RESULTS_DIR, name)
    ckpt_path, metrics_path = os.path.join(out_dir, "final_model.pth"), os.path.join(out_dir, "metrics.json")
    if not (os.path.exists(ckpt_path) and os.path.exists(metrics_path)):
        raise CLError(f"No trained '{name}' model found in {out_dir}. Run {name}\\run.py first.")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    learned = ckpt["experiences"]                                  # {name: [source folders]}
    all_items = list(cfg.EXPERIENCES.items())
    if all_items[:len(learned)] != list(learned.items()):
        raise CLError(f"The saved model learned {list(learned.items())}, but EXPERIENCES in config.py starts with "
                      f"{all_items[:len(learned)]}. Keep the old experiences exactly as they were and only append new ones.")
    pending = [n for n, _ in all_items[len(learned):]]
    if not pending:
        raise CLError(f"Nothing to add: '{name}' already learned every experience in config.py {list(learned)}. "
                      "Append the new domain to EXPERIENCES first (and put its folders in the dataset).")

    with open(metrics_path) as f:
        old = json.load(f)
    if len(old["acc"]) != len(learned):
        raise CLError(f"metrics.json has {len(old['acc'])} experiences but the model learned {len(learned)}.")
    history = [{"acc": old["acc"][i], "acc_source": old["acc_source"][i], "avg_acc": old["avg_acc"][i],
                "detailed": old["detailed"][i]} for i in range(len(learned))]

    print(f"\n########## {name.upper()} | adding {pending} to a model that knows {list(learned)} | device: {device} ##########")
    model = create_model(cfg.NUM_CLASSES, pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(device)

    # The method's memory/state is not stored in the checkpoint: rebuild it from the old experiences' data
    # (replay: the same memory images, because the random seed is the same | EWC: importance | KD: teacher).
    print("Rebuilding the method's memory of the old experiences ...")
    for k in range(len(learned)):
        strategy.after_experience(model, experience_dataset(k))

    for k in range(len(learned), len(cfg.EXPERIENCES)):
        learn_experience(model, strategy, k, history)
    return save_results(name, model, history)


def add_experience_cli(strategy, name):
    """Same as add_experience but prints a plain message instead of a traceback for fixable problems."""
    try:
        add_experience(strategy, name)
    except CLError as e:
        raise SystemExit(f"\n{e}")
