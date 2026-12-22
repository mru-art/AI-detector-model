"""Is this artwork human-drawn or AI-generated?  Pick the domain model that matches the artwork.

   python predict.py art.jpg --domain oil_painting          newest oil_painting model
   python predict.py art.jpg --domain sketch --choice best  the sketch model with the best recorded macro-F1
   python predict.py folder_with_images --domain anime      every image in the folder
   python predict.py art.jpg --model runs/<run>/<run>.pth   one specific model file
   python predict.py art.jpg --all-domains                  ask every domain's newest model (see the warning below)
   python predict.py --list                                 show all saved models
   python predict.py art.jpg --domain anime --show          also display the image

(--domain can be left out when only ONE domain has a trained model.)

Each model only knows its own domain. An oil-painting model judging an anime picture is guessing: use the model of
the domain the picture belongs to. --all-domains is for when you do not know the domain: only trust the answer of
the model whose domain matches the picture.

Use it from your own code:
   from predict import Detector
   det = Detector("runs/<run>/<run>.pth")      # or Detector.for_domain("oil_painting")
   result = det.predict(PIL_image)             # dict: verdict, p_ai, confidence, entropy, ...
"""
import argparse
import math
import os

import numpy as np
import torch
from PIL import Image

from config import DEVICE
from dataset import IMG_EXT, build_transform
from labels import is_real_source
from model_registry import domains_with_models, find_models, pick_model, resolve_model
from utils import load_checkpoint


# ----------------------------------------------------------------------------- confidence numbers
def analyse(crop_probs, real_ids, task):
    """crop_probs: [crops, classes] softmax outputs. Returns the final decision + confidence measures."""
    probs = crop_probs.mean(0)
    p_ai = float(probs[1]) if task == "binary" else float(1.0 - probs[real_ids].sum())
    crop_ai = crop_probs[:, 1] if task == "binary" else 1.0 - crop_probs[:, real_ids].sum(axis=1)
    order = np.argsort(-probs)
    top, second = int(order[0]), int(order[1])
    entropy = float(-(probs * np.log(np.clip(probs, 1e-12, 1))).sum() / math.log(len(probs)))
    return {
        "probs": probs, "p_ai": p_ai, "top": top, "second": second, "order": order,
        "margin": float(probs[top] - probs[second]), "entropy": entropy,
        "crops": len(crop_probs),
        "source_agree": int((crop_probs.argmax(1) == top).sum()),
        "ai_agree": int(((crop_ai >= 0.5) == (p_ai >= 0.5)).sum()),
    }


def confidence_word(p):
    c = max(p, 1 - p)
    return "very high" if c >= 0.95 else "high" if c >= 0.85 else "moderate" if c >= 0.70 else "low"


class Detector:
    """One saved model, ready to classify PIL images."""

    def __init__(self, model_path, tta=True, device=None):
        self.device = torch.device(device or DEVICE)
        self.path = model_path
        self.model, ckpt = load_checkpoint(model_path, self.device)
        self.domain = ckpt.get("domain") or "unknown"
        self.names, self.task = ckpt["class_names"], ckpt["task"]
        cfg = ckpt["config"]
        self.real_ids = [i for i, n in enumerate(self.names) if is_real_source(n)]   # only used by 'multiclass' models
        self.tta = tta and cfg["preprocess"] == "crop"
        self.transform = build_transform(cfg["preprocess"], cfg["image_size"], train=False, tta=self.tta)

    @classmethod
    def for_domain(cls, domain, choice="latest", **kw):
        return cls(pick_model(domain, choice)[0], **kw)

    @torch.no_grad()
    def predict(self, img):
        x = self.transform(img.convert("RGB"))
        x = x if x.ndim == 4 else x.unsqueeze(0)
        crop_probs = torch.softmax(self.model(x.to(self.device)).float(), dim=1).cpu().numpy()
        r = analyse(crop_probs, self.real_ids, self.task)
        r["verdict"] = "AI-GENERATED" if r["p_ai"] >= 0.5 else "HUMAN-DRAWN (real)"
        r["confidence"] = confidence_word(r["p_ai"])
        return r


def print_result(path, r, det):
    print(f"{os.path.basename(path)}")
    print(f"  Verdict:        {r['verdict']}  (P(AI) = {r['p_ai'] * 100:.2f}%, confidence: {r['confidence']})   "
          f"[{det.domain} model]")
    if det.task == "multiclass":
        t, s = r["top"], r["second"]
        names = det.names
        print(f"  Most likely:    {names[t]} ({r['probs'][t] * 100:.2f}%)   runner-up: {names[s]} ({r['probs'][s] * 100:.2f}%)   "
              f"margin: {r['margin'] * 100:.1f} points")
        print("  Probabilities:  " + " | ".join(f"{names[i]} {r['probs'][i] * 100:.1f}%" for i in r["order"]))
    print(f"  Certainty:      entropy {r['entropy']:.2f} (0 = sure, 1 = clueless)", end="")
    if r["crops"] > 1:
        print(f" | {r['ai_agree']}/{r['crops']} crops agree on real-vs-AI"
              + (f", {r['source_agree']}/{r['crops']} on the source" if det.task == "multiclass" else ""))
    else:
        print()
    notes = []
    if det.task == "multiclass" and r["probs"][r["top"]] < 0.6:
        notes.append("the exact source is uncertain - it may come from a generator this model has not learned")
    if r["crops"] > 1 and r["ai_agree"] < r["crops"]:
        notes.append("different parts of the image give different answers")
    if det.task == "multiclass" and r["entropy"] >= 0.85:
        notes.append("the model is unsure overall (probability is spread over many classes), "
                     "so even the real-vs-AI score is unreliable")
    if max(r["p_ai"], 1 - r["p_ai"]) < 0.7:
        notes.append("real-vs-AI decision is close to a coin flip; treat it with caution")
    for n in notes:
        print(f"  Note:           {n}")
    print()


def collect(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            files += sorted(os.path.join(p, f) for f in os.listdir(p) if os.path.splitext(f)[1].lower() in IMG_EXT)
        else:
            files.append(p)
    return files


def list_models():
    models = find_models()
    if not models:
        print("No saved models yet. Train one with:  python train.py")
        return
    here = os.path.dirname(os.path.abspath(__file__))
    print(f"{'domain':22s}{'trained (stamp)':18s}{'macro-F1':>10s}   file")
    for m in sorted(models, key=lambda m: (m["domain"], m["stamp"])):
        score = "-" if m["score"] is None else f"{m['score'] * 100:.2f}%"
        print(f"{m['domain']:22s}{m['stamp']:18s}{score:>10s}   {os.path.relpath(m['path'], here)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="image file(s) or folder(s)")
    ap.add_argument("--domain", default=None, help="which domain's model to use (e.g. oil_painting)")
    ap.add_argument("--model", default=None, help="a specific saved model (.pth); overrides --domain")
    ap.add_argument("--choice", choices=["latest", "best"], default="latest",
                    help="newest model of the domain (default) or the one with the best recorded macro-F1")
    ap.add_argument("--all-domains", action="store_true", help="use the newest model of EVERY domain")
    ap.add_argument("--list", action="store_true", help="list the saved models that were found and exit")
    ap.add_argument("--show", action="store_true", help="display each image with its prediction")
    ap.add_argument("--no_tta", action="store_true", help="use one centre crop instead of 5 crops")
    a = ap.parse_args()

    if a.list:
        return list_models()

    try:
        if a.all_domains:
            models = find_models()
            targets = [pick_model(d, a.choice, models)[0] for d in domains_with_models(models)]
            if not targets:
                raise LookupError("No saved model found. Train one first (python train.py).")
            print(f"Using the {a.choice} model of every domain: {len(targets)} models.\n"
                  "Only the model whose domain matches the artwork is reliable.\n")
        else:
            path, why = resolve_model(a.model, a.domain, a.choice)
            targets = [path]
            print(f"Model: {path}  ({why})")
    except LookupError as e:
        raise SystemExit(f"\n{e}")

    paths = collect(a.paths) or [input("Enter image path: ").strip().strip('"')]
    for target in targets:
        det = Detector(target, tta=not a.no_tta)
        print(f"\n--- {det.domain} model | classes: {det.names} | task: {det.task} | "
              f"{'5-crop' if det.tta else 'single-crop'} prediction ---\n")
        for path in paths:
            try:
                img = Image.open(path).convert("RGB")
            except Exception as e:
                print(f"{path}: could not open the image ({e})\n")
                continue
            r = det.predict(img)
            print_result(path, r, det)
            if a.show:
                import matplotlib.pyplot as plt
                plt.imshow(img)
                plt.title(f"{r['verdict']} - P(AI) {r['p_ai'] * 100:.1f}%  [{det.domain} model]")
                plt.axis("off")
                plt.show()


if __name__ == "__main__":
    main()
