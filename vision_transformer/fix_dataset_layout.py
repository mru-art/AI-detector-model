"""Turn your existing dataset folders (AI_LD_<style>, AI_SD_<style>, <style>, real, inpainting, text2image) into
the layout the code expects, IN PLACE, without copying (files are moved = instant on the same drive):

  BEFORE (inside train/ validation/ test/)               AFTER
  AI_LD_art_nouveau ... AI_LD_ukiyo-e   (10 folders)  -> ai_ld_artbench       (AI paintings, Latent Diffusion)
  AI_SD_art_nouveau ... AI_SD_ukiyo-e   (10 folders)  -> ai_sd_artbench       (AI paintings, Stable Diffusion)
  art_nouveau baroque ... realism ... ukiyo_e (10)    -> real_artbench        (human-drawn paintings)
  real                                                -> real_anime           (human-drawn anime)
  inpainting                                          -> ai_inpaint_anime     (AI-edited anime)
  text2image                                          -> ai_t2i_anime         (fully AI anime)

Why: the code treats a folder as human-drawn ONLY if its name starts with "real". Without this step the human painting
folders (art_nouveau, baroque, ...) would be trained as AI art.
File names get the old folder name as a prefix (art_nouveau__12.jpg) so files with the same name never overwrite each other.

How to use: 1) set DATA_DIR below  2) run it once with DRY_RUN = True and read the plan
            3) set DRY_RUN = False and run it again  4) python check_dataset.py --data_dir "<DATA_DIR>"
Nothing is deleted: images removed by BALANCE_REAL_AI are moved to <DATA_DIR>_unused and can be moved back."""
import hashlib
import os
import random
import re
from multiprocessing import Pool

from PIL import Image

# ----------------------------------------------------------------------------- edit these
DATA_DIR = r"C:\7th_sem_project\ai_art_and_image_detector_cl\AI_art_and_image_detector_with_continual_Learning\dataset_unfixed"
DRY_RUN = False                 # True = only print the plan, change nothing
BALANCE_REAL_AI = True         # per domain and split: as many AI images as human-drawn ones (surplus -> DATA_DIR + "_unused")
SHRINK_ARTBENCH_TO = 256       # AI-ArtBench: SD images are 768 px, real/LD 256 px -> resolution would give the answer away.
                               # Bigger images in the paintings folders are shrunk to this size (None = keep as they are)
SEED = 42
WORKERS = max(1, (os.cpu_count() or 2) - 1)
MAX_PATH = 240                 # Windows stops at 260 characters per path: longer file names are shortened (+ a short hash)
# ------------------------------------------------------------------------------------

SPLITS = ("train", "validation", "test")
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
ARTBENCH_STYLES = {"art_nouveau", "baroque", "expressionism", "impressionism", "post_impressionism",
                   "realism", "renaissance", "romanticism", "surrealism", "ukiyo_e"}


def lp(path):
    """Windows 'extended-length' form of a path (\\\\?\\C:\\...). Lets the script move files whose CURRENT path is longer than
    260 characters, which normal Windows calls refuse. On other systems the path is returned unchanged."""
    if os.name != "nt":
        return path
    path = os.path.abspath(path)
    if path.startswith("\\\\?\\"):
        return path
    if path.startswith("\\\\"):                                   # network path \\server\share
        return "\\\\?\\UNC\\" + path[2:]
    return "\\\\?\\" + path


TARGETS = {"real_artbench", "ai_ld_artbench", "ai_sd_artbench", "real_anime", "ai_inpaint_anime", "ai_t2i_anime"}


def classify(folder):
    """-> (target folder, name prefix, already_converted) for a folder found inside a split, or None if not recognised."""
    if folder in TARGETS:                                  # converted in an earlier (interrupted) run: keep its files
        return folder, "", True
    if folder.startswith("AI_LD_"):
        return "ai_ld_artbench", folder[len("AI_LD_"):], False
    if folder.startswith("AI_SD_"):
        return "ai_sd_artbench", folder[len("AI_SD_"):], False
    if folder == "real":
        return "real_anime", "", False
    if folder == "inpainting":
        return "ai_inpaint_anime", "", False
    if folder == "text2image":
        return "ai_t2i_anime", "", False
    if folder.lower().replace("-", "_") in ARTBENCH_STYLES:
        return "real_artbench", folder, False
    return None


def fit_name(name, folder):
    """Shorten a file name (keeping its start, extension and a hash of the full name) so folder + name fits MAX_PATH."""
    room = MAX_PATH - len(folder) - 1
    if len(name) <= room:
        return name, False
    stem, ext = os.path.splitext(name)
    keep = room - len(ext) - 9
    if keep < 8:
        raise SystemExit(f"The dataset folder path is too long for Windows ({len(folder)} characters before the file name). "
                         f"Move the dataset to a shorter path such as C:\\art_dataset and set DATA_DIR again.")
    return f"{stem[:keep]}_{hashlib.md5(name.encode('utf-8')).hexdigest()[:8]}{ext}", True


def domain_of(target):
    return "artbench" if target.endswith("artbench") else "anime"


def plan_split(split_dir, split):
    """-> list of (src, target_folder, new_name) for every image, plus the folders that were not recognised."""
    items, unknown = [], []
    for entry in sorted(os.scandir(split_dir), key=lambda e: e.name):
        if not entry.is_dir():
            continue
        rule = classify(entry.name)
        if rule is None:
            unknown.append(entry.name)
            continue
        target, prefix, _already = rule
        for root, _dirs, files in os.walk(entry.path):
            for f in sorted(files):
                if os.path.splitext(f)[1].lower() not in IMG_EXT:
                    continue
                rel = os.path.relpath(os.path.join(root, f), entry.path).replace(os.sep, "__")
                items.append((os.path.join(root, f), target, f"{prefix}__{rel}" if prefix else rel))
    return items, unknown


def balance(items, rng):
    """Per domain: keep every human-drawn image and about as many AI images in total (shared equally by the AI folders).
    Returns (kept, surplus)."""
    kept, surplus = [], []
    for domain in ("artbench", "anime"):
        part = [it for it in items if domain_of(it[1]) == domain]
        real = [it for it in part if it[1].startswith("real")]
        ai_by_folder = {}
        for it in part:
            if not it[1].startswith("real"):
                ai_by_folder.setdefault(it[1], []).append(it)
        kept += real
        if not ai_by_folder:
            continue
        per_folder = -(-len(real) // len(ai_by_folder))                  # ceil
        for folder, folder_items in sorted(ai_by_folder.items()):
            folder_items = list(folder_items)
            rng.shuffle(folder_items)
            kept += folder_items[:per_folder]
            surplus += folder_items[per_folder:]
    return kept, surplus


def shrink_one(path):
    try:
        with Image.open(path) as im:
            if max(im.size) <= SHRINK_ARTBENCH_TO:
                return 0
            scale = SHRINK_ARTBENCH_TO / max(im.size)
            small = im.convert("RGB").resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.LANCZOS)
        if os.path.splitext(path)[1].lower() in (".jpg", ".jpeg"):
            small.save(path, quality=95)
        else:
            small.save(path)
        return 1
    except Exception as e:
        print(f"[skipped shrink] {path}: {e}")
        return 0


def anime_id(name):
    m = re.match(r"(\d+)", name)
    return m.group(1) if m else None


def main():
    rng = random.Random(SEED)
    unused_root = DATA_DIR.rstrip("\\/") + "_unused"
    all_moves, all_surplus, ids_per_split, shortened = [], [], {}, 0
    print(f"Dataset: {DATA_DIR}\n")
    for split in SPLITS:
        split_dir = os.path.join(DATA_DIR, split)
        if not os.path.isdir(split_dir):
            raise SystemExit(f"Folder not found: {split_dir}  (check DATA_DIR)")
        items, unknown = plan_split(split_dir, split)
        if unknown:
            print(f"[{split}] NOT recognised, left untouched: {unknown}")
        kept, surplus = balance(items, rng) if BALANCE_REAL_AI else (items, [])
        for src, t, n in kept:
            name, short = fit_name(n, os.path.join(DATA_DIR, split, t))
            all_moves.append((src, os.path.join(DATA_DIR, split, t, name)))
            shortened += short
        for src, t, n in surplus:
            name, short = fit_name(n, os.path.join(unused_root, split, t))
            all_surplus.append((src, os.path.join(unused_root, split, t, name)))
            shortened += short
        ids_per_split[split] = {anime_id(n) for _, t, n in kept if t.endswith("anime")} - {None}

        counts = {}
        for _, t, _ in kept:
            counts[t] = counts.get(t, 0) + 1
        print(f"[{split}] " + ", ".join(f"{t}: {c}" for t, c in sorted(counts.items())) +
              (f"   (+{len(surplus)} surplus AI images -> unused)" if surplus else ""))

    real = sum(1 for _, d in all_moves if os.path.basename(os.path.dirname(d)).startswith("real"))
    print(f"\nTotal after the move: {len(all_moves)} images ({real} human-drawn, {len(all_moves) - real} AI)")
    too_long = sum(1 for src, _ in all_moves + all_surplus if len(os.path.abspath(src)) >= 260)
    if too_long:
        print(f"{too_long} files currently have a path longer than Windows' 260-character limit "
              f"(the script moves them with extended-length paths).")
    if shortened:
        print(f"{shortened} very long file names are shortened (start of the name + a short hash) to stay under Windows' path limit.")

    # leakage check for AniPro: the same sample ID must not appear in two splits (heuristic: leading digits of the file name)
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        both = ids_per_split[a] & ids_per_split[b]
        if both:
            print(f"WARNING: {len(both)} anime sample IDs appear in both '{a}' and '{b}' (e.g. {sorted(both)[:3]}). "
                  f"If these IDs link a human image to its AI copies, the test results will be inflated: re-split AniPro BY ID "
                  f"(see prepare_dataset.py).")

    if DRY_RUN:
        print("\nDRY_RUN = True -> nothing was changed. Set DRY_RUN = False and run again.")
        return

    failed = []
    for src, dst in all_moves + all_surplus:
        if os.path.normcase(os.path.abspath(src)) == os.path.normcase(os.path.abspath(dst)):
            continue                                                       # already in place (re-run after an interruption)
        try:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.replace(lp(src), lp(dst))
        except OSError as e:
            failed.append((src, e))
    if failed:
        print(f"\n{len(failed)} files could NOT be moved, for example:")
        for src, e in failed[:3]:
            print(f"  {src}\n    -> {e}")
        raise SystemExit("Everything else was moved. Fix the cause (usually a path that is too long: move the dataset closer to "
                         "the drive root, or enable Windows long paths) and run this script again - it continues where it stopped.")
    for split in SPLITS:                                                   # remove the old folders that are now empty
        for entry in os.scandir(os.path.join(DATA_DIR, split)):
            if entry.is_dir() and classify(entry.name) is not None and not classify(entry.name)[2]:
                for root, dirs, files in os.walk(entry.path, topdown=False):
                    if not files and not os.listdir(root):
                        os.rmdir(root)
    print("Moved all files.")

    if SHRINK_ARTBENCH_TO:
        to_check = [d for _, d in all_moves if domain_of(os.path.basename(os.path.dirname(d))) == "artbench"]
        with Pool(WORKERS) as pool:
            n = sum(pool.imap_unordered(shrink_one, to_check, chunksize=256))
        print(f"Shrunk {n} paintings images to at most {SHRINK_ARTBENCH_TO} px.")
    print(f"\nDone. Next: python check_dataset.py --data_dir \"{DATA_DIR}\"")


if __name__ == "__main__":
    main()