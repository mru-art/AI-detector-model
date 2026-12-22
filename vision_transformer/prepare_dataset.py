"""Build the domain folders for the two datasets used so far (AI-ArtBench and AniPro) from the raw downloads.

  1. Kaggle  ravidussilva/real-ai-art   (AI-ArtBench)  -> unzip it, it contains  Real_AI_SD_LD_Dataset/train  and  /test
  2. Hugging Face  YAN-LIU05/AniPro                    -> extract its zips (7-Zip + the password of each archive),
                                                          you get  AniPrO/real  AniPrO/inpainting  AniPrO/text2image
  3. Edit the paths below, then run:   python prepare_dataset.py

Result (every sub-folder = one source; folders starting with 'real' = human-drawn, all others = AI):
  datasets/paintings/{train,validation,test}/real_artbench  ai_ld_artbench  ai_sd_artbench     <- AI-ArtBench
  datasets/anime/{train,validation,test}/real_anime  ai_inpaint_anime  ai_t2i_anime            <- AniPro
(Each dataset becomes ONE DOMAIN folder = one model. Change ARTBENCH_DOMAIN / ANIPRO_DOMAIN to use other folder names.)
For other datasets (WikiArt, OpenBrush-75K, StyleBreeder, ...) use build_domain.py and hf_export.py instead.
Nothing is deleted or changed in the downloads; files are copied (and shrunk where MAX_SIDE says so)."""
import os
import random
import shutil
from multiprocessing import Pool

from PIL import Image
from tqdm import tqdm

from config import DATASETS_DIR

# ----------------------------------------------------------------------------- edit these
ARTBENCH_DIR = r"D:\downloads\real-ai-art\Real_AI_SD_LD_Dataset"   # contains train/ and test/   ("" = skip this dataset)
ANIPRO_DIR = r"D:\downloads\AniPrO"                                 # contains real/ inpainting/ text2image/   ("" = skip)
OUT_DIR = DATASETS_DIR                                              # the datasets/ folder next to vision_transformer/
ARTBENCH_DOMAIN = "paintings"                                       # -> datasets/paintings/
ANIPRO_DOMAIN = "anime"                                             # -> datasets/anime/

ARTBENCH_VAL_FRACTION = 0.10        # AI-ArtBench only has train/test -> this share of train becomes validation
ANIPRO_SPLIT = (0.70, 0.10, 0.20)   # AniPro has no split -> train / validation / test, split BY SAMPLE ID (see note)
BALANCE_REAL_AI = True              # in every domain and split: about as many AI images as human-drawn ones
MAX_SIDE = {"artbench": 256,        # AI-ArtBench: real = 256 px, LD = 256 px but SD = 768 px. Shrinking SD to 256 px
            "anime": None}          #   removes the "resolution gives it away" shortcut. None = keep the original size.
SEED = 42
DRY_RUN = False                     # True = only print what would be copied
WORKERS = max(1, (os.cpu_count() or 2) - 1)
# NOTE on AniPro: the same sample ID links a human-drawn image to its AI-inpainted and AI-generated versions.
# They must all land in the SAME split, otherwise the model sees the real image in training and its AI copy in
# the test set (leakage). That is why AniPro is split by ID.
# ------------------------------------------------------------------------------------

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
SPLITS = ("train", "validation", "test")


def is_image(name):
    return os.path.splitext(name)[1].lower() in IMG_EXT


def sample(items, n, rng):
    items = list(items)
    rng.shuffle(items)
    return items[:n]


def balance(real_items, ai_groups, rng):
    """Keep all human-drawn images; shrink the AI groups so that together they match the human-drawn count."""
    if not BALANCE_REAL_AI or not ai_groups:
        return ai_groups
    per_group = -(-len(real_items) // len(ai_groups))                 # ceil
    return {g: sample(items, per_group, rng) for g, items in ai_groups.items()}


# ----------------------------------------------------------------------------- AI-ArtBench
def scan_artbench(split_dir):
    """-> {"real_artbench": [(path, new_name)], "ai_ld_artbench": [...], "ai_sd_artbench": [...]}"""
    groups = {"real_artbench": [], "ai_ld_artbench": [], "ai_sd_artbench": []}
    for d in sorted(os.scandir(split_dir), key=lambda e: e.name):
        if not d.is_dir():
            continue
        if d.name.startswith("AI_LD_"):
            group, style = "ai_ld_artbench", d.name[len("AI_LD_"):]
        elif d.name.startswith("AI_SD_"):
            group, style = "ai_sd_artbench", d.name[len("AI_SD_"):]
        else:
            group, style = "real_artbench", d.name                    # the human-made ArtBench-10 folders
        for f in sorted(os.scandir(d.path), key=lambda e: e.name):
            if f.is_file() and is_image(f.name):
                groups[group].append((f.path, f"{style}__{f.name}"))
    return groups


def plan_artbench(rng):
    jobs = []                                                         # (src, dst, max_side)
    train_groups = scan_artbench(os.path.join(ARTBENCH_DIR, "train"))
    test_groups = scan_artbench(os.path.join(ARTBENCH_DIR, "test"))
    per_split = {"train": {}, "validation": {}, "test": test_groups}
    for g, items in train_groups.items():
        items = list(items)
        rng.shuffle(items)
        n_val = int(len(items) * ARTBENCH_VAL_FRACTION)
        per_split["validation"][g], per_split["train"][g] = items[:n_val], items[n_val:]
    for split, groups in per_split.items():
        real = groups["real_artbench"]
        ai = balance(real, {g: v for g, v in groups.items() if g != "real_artbench"}, rng)
        for g, items in {"real_artbench": real, **ai}.items():
            jobs += [(src, os.path.join(OUT_DIR, ARTBENCH_DOMAIN, split, g, name), MAX_SIDE["artbench"]) for src, name in items]
    return jobs


# ----------------------------------------------------------------------------- AniPro
def plan_anipro(rng):
    real_dir = os.path.join(ANIPRO_DIR, "real")
    real_files = {os.path.splitext(f)[0]: os.path.join(real_dir, f) for f in os.listdir(real_dir) if is_image(f)}
    ids = sorted(real_files, key=lambda s: (len(s), s))
    rng.shuffle(ids)
    n_train, n_val = int(len(ids) * ANIPRO_SPLIT[0]), int(len(ids) * ANIPRO_SPLIT[1])
    split_of = {i: "train" for i in ids[:n_train]}
    split_of.update({i: "validation" for i in ids[n_train:n_train + n_val]})
    split_of.update({i: "test" for i in ids[n_train + n_val:]})

    def ai_files(kind, sample_id):
        folder = os.path.join(ANIPRO_DIR, kind, sample_id)
        if not os.path.isdir(folder):
            return []
        return [(os.path.join(folder, f), f"{sample_id}__{f}") for f in sorted(os.listdir(folder)) if is_image(f)]

    jobs = []
    for sample_id, split in split_of.items():
        src = real_files[sample_id]
        jobs.append((src, os.path.join(OUT_DIR, ANIPRO_DOMAIN, split, "real_anime", os.path.basename(src)), MAX_SIDE["anime"]))
        options = {"ai_inpaint_anime": ai_files("inpainting", sample_id), "ai_t2i_anime": ai_files("text2image", sample_id)}
        options = {g: f for g, f in options.items() if f}
        if BALANCE_REAL_AI and options:                               # one AI version per human-drawn image
            g = rng.choice(sorted(options))
            options = {g: options[g]}
        for g, files in options.items():
            jobs += [(s, os.path.join(OUT_DIR, ANIPRO_DOMAIN, split, g, name), MAX_SIDE["anime"]) for s, name in files]
    return jobs


# ----------------------------------------------------------------------------- copying
def copy_one(job):
    src, dst, max_side = job
    if os.path.exists(dst):
        return 0                                                      # already done (the script can be re-run)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        if max_side:
            with Image.open(src) as im:
                if max(im.size) > max_side:
                    scale = max_side / max(im.size)
                    resized = im.convert("RGB").resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))),
                                                       Image.LANCZOS)
                    ext = os.path.splitext(dst)[1].lower()
                    if ext in (".jpg", ".jpeg"):
                        resized.save(dst, quality=95)
                    else:
                        resized.save(dst)
                    return 1
        shutil.copy2(src, dst)
        return 1
    except Exception as e:                                            # a broken file must not stop a 200k-image copy
        print(f"[skipped] {src}: {e}")
        return 0


def summarise(jobs):
    counts = {}
    for _, dst, _ in jobs:
        domain, split, folder = os.path.relpath(dst, OUT_DIR).split(os.sep)[:3]
        counts[(domain, split, folder)] = counts.get((domain, split, folder), 0) + 1
    for domain in sorted({d for d, _, _ in counts}):
        print(f"\ndatasets/{domain}/\n{'':20s}" + "".join(f"{s:>12s}" for s in SPLITS))
        for f in sorted({f for d, _, f in counts if d == domain}):
            print(f"{f:20s}" + "".join(f"{counts.get((domain, s, f), 0):12d}" for s in SPLITS))
    print("(folders starting with 'real' = human-drawn, all others = AI-generated)\n")


def main():
    rng = random.Random(SEED)
    jobs = []
    if ARTBENCH_DIR:
        print("Scanning AI-ArtBench ...")
        jobs += plan_artbench(rng)
    if ANIPRO_DIR:
        print("Scanning AniPro ...")
        jobs += plan_anipro(rng)
    if not jobs:
        raise SystemExit("Nothing to do: set ARTBENCH_DIR and/or ANIPRO_DIR at the top of this file.")
    summarise(jobs)
    if DRY_RUN:
        print("DRY_RUN = True -> nothing was copied.")
        return
    with Pool(WORKERS) as pool:
        done = sum(tqdm(pool.imap_unordered(copy_one, jobs, chunksize=64), total=len(jobs), desc="copying"))
    print(f"\nDone: {done} files written to {OUT_DIR} ({len(jobs) - done} already existed or were skipped).")
    print("Next: python check_dataset.py --all")


if __name__ == "__main__":
    main()
