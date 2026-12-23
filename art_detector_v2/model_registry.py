"""Finds the saved models. One folder per training run:

    runs/<domain>_<YYYYMMDD_HHMMSS>/<domain>_<YYYYMMDD_HHMMSS>.pth      <- the model (name = domain + date/time stamp)

so "the newest oil_painting model" is simply the oil_painting run with the latest time stamp.
Use it from your own code (a web service, a notebook, ...):

    from model_registry import load_model
    model, ckpt = load_model("oil_painting")                 # newest model of that domain
    model, ckpt = load_model("oil_painting", choice="best")  # the one with the best recorded macro-F1
"""
import json
import os
import re
from datetime import datetime

import torch

from config import DEVICE, HERE

RUNS_DIR = os.path.join(HERE, "runs")
CL_RESULTS_DIR = os.path.join(HERE, "continual_learning", "results")
RUN_RE = re.compile(r"^(?P<domain>.+)_(?P<stamp>\d{8}_\d{6})$")


def _recorded_score(folder):
    """macro-F1 stored next to a model (test metrics first, validation metrics otherwise), else None."""
    for fname, read in (("test_metrics.json", lambda j: j["classification"]["macro_f1"]),
                        ("val_metrics.json", lambda j: j["classification"]["macro_f1"]),
                        ("metrics.json", lambda j: j["summary"]["final_macro_f1"])):       # continual learning
        f = os.path.join(folder, fname)
        if os.path.isfile(f):
            try:
                with open(f) as fh:
                    return float(read(json.load(fh)))
            except Exception:
                continue
    return None


def _entry(path, domain, stamp):
    mtime = os.path.getmtime(path)
    return {"path": path, "domain": domain, "mtime": mtime,
            "stamp": stamp or datetime.fromtimestamp(mtime).strftime("%Y%m%d_%H%M%S"),
            "score": _recorded_score(os.path.dirname(path))}


def find_models(runs_dir=RUNS_DIR, include_continual=True):
    """Every saved model: [{path, domain, stamp, mtime, score}], oldest first."""
    models = []
    if os.path.isdir(runs_dir):
        for run in sorted(os.listdir(runs_dir)):
            folder = os.path.join(runs_dir, run)
            m = RUN_RE.match(run)
            path = os.path.join(folder, f"{run}.pth")
            if not os.path.isfile(path):                       # model of an older version of the code
                path = os.path.join(folder, "best_model.pth")
            if os.path.isfile(path):
                models.append(_entry(path, m.group("domain") if m else run, m.group("stamp") if m else None))
    if include_continual and os.path.isdir(CL_RESULTS_DIR):    # the multi-domain continual-learning models
        for method in sorted(os.listdir(CL_RESULTS_DIR)):
            path = os.path.join(CL_RESULTS_DIR, method, "final_model.pth")
            if os.path.isfile(path):
                models.append(_entry(path, f"continual_{method}", None))
    return sorted(models, key=lambda m: m["stamp"])


def domains_with_models(models=None):
    return sorted({m["domain"] for m in (models if models is not None else find_models())})


def pick_model(domain, choice="latest", models=None):
    """-> (path, short explanation). Raises LookupError with a helpful message when there is nothing to pick."""
    models = models if models is not None else find_models()
    mine = [m for m in models if m["domain"] == domain]
    if not mine:
        have = domains_with_models(models)
        raise LookupError(f"No saved model for domain '{domain}'. "
                          + (f"Domains that have a model: {', '.join(have)}." if have
                             else "Nothing has been trained yet: run  python train.py  first."))
    if choice == "best":
        scored = [m for m in mine if m["score"] is not None]
        if scored:
            m = max(scored, key=lambda m: m["score"])
            return m["path"], f"best recorded macro-F1 of the '{domain}' models = {m['score'] * 100:.2f}%"
    m = mine[-1]
    return m["path"], f"newest '{domain}' model ({m['stamp']})"


def resolve_model(model=None, domain=None, choice="latest"):
    """The model file the user means -> (path, explanation).
    --model wins; else --domain; else the only domain that has a model; else a helpful error."""
    if model:
        if not os.path.isfile(model):
            raise LookupError(f"Model file not found: {model}")
        return model, "chosen with --model"
    models = find_models()
    if domain is None:
        have = domains_with_models(models)
        if not have:
            raise LookupError("No saved model found. Train one first (python train.py) or pass --model <file.pth>.")
        if len(have) > 1:
            raise LookupError(f"Models exist for several domains: {', '.join(have)}.\n"
                              f"Say which one with  --domain <name>  (or give a file with --model <file.pth>).")
        domain = have[0]
    return pick_model(domain, choice, models)


def load_model(domain, choice="latest", device=None):
    """Load the newest (or best) model of a domain -> (model in eval mode, checkpoint dict with class_names etc.)."""
    from utils import load_checkpoint
    path, _ = pick_model(domain, choice)
    return load_checkpoint(path, torch.device(device or DEVICE))
