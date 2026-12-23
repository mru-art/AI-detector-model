"""Test after every experience, measure forgetting, and write the final report."""
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from metrics import binary_view, calculate_metrics

from .data import Items, loader


@torch.no_grad()
def predict(model, paths, cfg, frozen, device, tta=False):
    """-> [n, classes] probabilities, in the order of paths."""
    model.eval()
    tta = tta and frozen["preprocess"] == "crop"
    data = Items([(p, 0) for p in paths], frozen, train=False, tta=tta)
    out = []
    for x, _, _ in loader(data, max(1, cfg.batch_size // 5) if tta else cfg.batch_size, cfg.num_workers, False, device):
        x = x.to(device, non_blocking=True)
        crops = x.shape[1] if x.ndim == 5 else 1
        x = x.flatten(0, 1) if x.ndim == 5 else x
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            logits = model(x)
        p = torch.softmax(logits.float(), 1)
        out.append(p.view(-1, crops, p.shape[1]).mean(1).cpu().numpy())
    return np.concatenate(out)


def p_ai(probs, task):
    return probs[:, 1] if task == "binary" else 1.0 - probs[:, 0]


def evaluate(model, eval_sets, labels, cfg, frozen, device, tta=False):
    """eval_sets: [{"real": [paths], label: [paths]}] in the order learned.
    -> (summary for the history, everything needed for the final report)"""
    index, paths, source = {}, [], []                      # every test image once
    for label, sets in zip(labels, eval_sets):
        for kind, items in sets.items():
            for p in items:
                name = Path(p).name
                if name not in index:
                    index[name] = len(paths)
                    paths.append(p)
                    source.append(0 if kind == "real" else labels.index(label) + 1)
    probs = predict(model, paths, cfg, frozen, device, tta)
    source = np.array(source)
    is_ai = (source > 0).astype(int)
    said_ai = (p_ai(probs, frozen["task"]) >= 0.5).astype(int)

    acc, recall, label_acc = {}, {}, {}
    for i, (label, sets) in enumerate(zip(labels, eval_sets)):
        ids = np.array([index[Path(p).name] for items in sets.values() for p in items])
        ai_ids = ids[source[ids] > 0]
        acc[label] = float((said_ai[ids] == is_ai[ids]).mean())
        recall[label] = float(said_ai[ai_ids].mean())
        if frozen["task"] == "multiclass":
            label_acc[label] = float((probs[ai_ids].argmax(1) == i + 1).mean())

    summary = {"after": labels[-1], "acc": acc, "ai_recall": recall, "label_acc": label_acc,
               "avg_acc": float(np.mean(list(acc.values()))),
               "real_recall": float(1 - said_ai[is_ai == 0].mean()),
               "accuracy": float(accuracy_score(is_ai, said_ai)),
               "macro_f1": float(f1_score(is_ai, said_ai, average="macro", zero_division=0)),
               "roc_auc": float(roc_auc_score(is_ai, p_ai(probs, frozen["task"])))}
    return summary, {"probs": probs, "source": source, "is_ai": is_ai}


def forgetting(history, t, key):
    """Mean over older experiences of (best it ever was) - (what it is after experience t)."""
    if t == 0 or not history[t][key]:
        return None
    labels = list(history[t][key])[:t]
    return float(np.mean([max(history[s][key][n] for s in range(j, t)) - history[t][key][n]
                          for j, n in enumerate(labels)]))


def write_report(folder, history, raw, labels, task):
    """test_metrics.json, metrics.json, tables.txt and plots. -> the summary dict"""
    from visualize import plt, save_binary_roc, save_confusion_matrix   # matplotlib only when needed

    folder = Path(folder)
    probs, source, is_ai = raw["probs"], raw["source"], raw["is_ai"]
    names = ["real"] + labels
    y = is_ai if task == "binary" else source
    classes = ["real", "ai_generated"] if task == "binary" else names
    m, cm, report = calculate_metrics(y, probs.argmax(1), probs, classes)
    binary, _, score = binary_view(source, probs, names, task)
    t = len(history) - 1
    last = history[t]
    summary = {"final_avg_acc": last["avg_acc"], "final_accuracy": binary["accuracy"],
               "final_macro_f1": float(m["macro_f1"]), "final_roc_auc": binary.get("roc_auc"),
               "final_real_recall": binary["real_recall"], "final_ai_recall": binary["recall_ai"],
               "avg_incremental_acc": float(np.mean([h["avg_acc"] for h in history])),
               "forgetting_accuracy": forgetting(history, t, "acc"),
               "forgetting_ai_detection": forgetting(history, t, "ai_recall")}
    dump = lambda obj, name: (folder / name).write_text(json.dumps(obj, indent=2, default=float))
    dump({"classification": m, "real_vs_ai": binary}, "test_metrics.json")
    dump({"summary": summary, "labels": labels, "history": history}, "metrics.json")

    w = max(map(len, labels)) + 2
    lines = []
    for key, title in (("acc", "Human-vs-AI accuracy per experience"), ("ai_recall", "AI images detected per label"),
                       ("label_acc", "Correct generator named (multiclass)")):
        if not history[t][key]:
            continue
        lines += [f"\n{title}: columns = after experience 1, 2, ...",
                  " " * w + "".join(f"{'E' + str(i + 1):>7}" for i in range(len(history)))]
        lines += [f"{n:<{w}}" + "".join(f"{h[key][n] * 100:6.1f}%" if n in h[key] else f"{'-':>7}" for h in history)
                  for n in history[t][key]]
    text = "\n".join(lines)
    (folder / "tables.txt").write_text(text + f"\n\n{report}\nSUMMARY: {summary}\n")

    save_confusion_matrix(cm, classes, str(folder / "confusion_matrix.png")) if len(classes) <= 20 else None
    save_binary_roc(is_ai, score, str(folder / "roc_real_vs_ai.png"))
    n = len(labels)
    grid = np.full((n, n), np.nan)
    for j, h in enumerate(history):
        for i, label in enumerate(labels):
            if label in h["acc"]:
                grid[i, j] = h["acc"][label]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10 + n * 0.3, 4 + n * 0.2), width_ratios=[1.3, 1])
    im = a.imshow(grid, vmin=0.5, vmax=1, cmap="viridis", aspect="auto")
    a.set_yticks(range(n), labels)
    a.set_xlabel("after experience")
    a.set_title("Accuracy on each experience (forgetting = fading to the right)")
    fig.colorbar(im, ax=a)
    b.plot(range(1, n + 1), [h["avg_acc"] for h in history], marker="o", label="average over experiences")
    b.plot(range(1, n + 1), [h["real_recall"] for h in history], marker=".", label="human art kept as human")
    b.set_xlabel("experiences learned")
    b.legend()
    fig.tight_layout()
    fig.savefig(folder / "continual_learning.png", dpi=130)
    plt.close(fig)
    print(text)
    return summary
