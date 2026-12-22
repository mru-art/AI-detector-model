"""Build datasets/<domain>/{train,validation,test}/<source>/ from folders of raw images.

Use it for any dataset that has no ready-made train/validation/test split (WikiArt, OpenBrush-75K, StyleBreeder, ...):
first get the images of ONE domain into plain folders (hf_export.py does that for Hugging Face datasets), then:

  python build_domain.py --domain oil_painting ^
      --real wikiart=D:\\raw\\wikiart_oil      --real openbrush=D:\\raw\\openbrush_oil ^
      --ai   stylebreeder=D:\\raw\\sb_oil      --ai sdxl=D:\\raw\\sdxl_oil ^
      --balance --dedupe exact --dry_run

  --real NAME=FOLDER   human-drawn images (sub-folders are searched too)   -> source folder  real_<NAME>
  --ai   NAME=FOLDER   AI-generated images                                  -> source folder  ai_<NAME>
  (repeat --real / --ai as often as you like; ^ is the Windows line continuation, use \\ on Linux/macOS)

Run it with --dry_run first: it only prints what would happen. Then run it again without --dry_run.

What it does, in this order
  1. --dedupe exact|visual|none  drop duplicate images BEFORE splitting, so one picture can never be in train and test.
                                 'exact' = byte-identical files (safe, default); 'visual' = also resized / re-compressed
                                 copies (can wrongly merge very similar simple drawings, check the printed numbers).
                                 A picture that appears as human AND as AI is dropped completely (label conflict).
  2. --max_per_source N          random sample of at most N images per source
  3. --balance                   as many AI as human-drawn images in total, shared equally between the sources
  4. split                       --split 0.8 0.1 0.1 (train / validation / test), per source, random but reproducible.
                                 --group_regex REGEX keeps images with the same group key (the first regex group, applied to
                                 the file name without extension) together in ONE split, across sources. Use it when
                                 files belong together, e.g. a drawing and its AI edit that share an ID: "^(\\d+)"
  5. write the files             --max_side N shrinks bigger images (aspect kept); --format jpg|png converts everything to ONE
                                 format (removes the "all human images are JPEG, all AI images PNG" shortcut);
                                 --mode copy|move|link decides what happens to images that are NOT changed
Everything is listed in datasets/<domain>/manifest.csv (new file, original file, source, split)."""
import argparse
import csv
import hashlib
import os
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool

from PIL import Image
from tqdm import tqdm

from config import DATASETS_DIR, DOMAIN_NAME_RULE
from data_tools import SPLITS, dhash, list_images, lp, md5_of_file


# ----------------------------------------------------------------------------- planning helpers
def parse_sources(pairs, prefix):
    out = []
    for p in pairs or []:
        if "=" not in p:
            raise SystemExit(f"--{prefix} expects NAME=FOLDER, got '{p}'")
        name, folder = p.split("=", 1)
        name = name.strip()
        name = name[len(prefix) + 1:] if name.lower().startswith(prefix + "_") else name
        if not re.fullmatch(DOMAIN_NAME_RULE, name):
            raise SystemExit(f"Source name '{name}': use letters, digits, '_' or '-' only.")
        if not os.path.isdir(folder):
            raise SystemExit(f"Folder not found for --{prefix} {name}: {folder}")
        out.append((f"{prefix}_{name}", folder))
    return out


def waterfill(sizes, total):
    """Give every source a quota <= its size so that the quotas add up to ~total, sharing equally."""
    quota, remaining = {k: 0 for k in sizes}, total
    active = {k for k, v in sizes.items() if v > 0}
    while remaining > 0 and active:
        share = max(1, remaining // len(active))
        for k in sorted(active):
            give = min(share, sizes[k] - quota[k], remaining)
            quota[k] += give
            remaining -= give
            if quota[k] >= sizes[k]:
                active.discard(k)
    return quota


def dedupe(items, how, workers):
    """items: [(source, path)] in priority order. Returns (kept, report)."""
    if how == "none":
        return items, "no duplicate removal"
    fn = md5_of_file if how == "exact" else dhash
    with Pool(workers) as pool:
        hashes = list(tqdm(pool.imap(fn, [p for _, p in items], chunksize=32), total=len(items), desc=f"hashing ({how})"))
    groups = defaultdict(list)
    for idx, h in enumerate(hashes):
        if h is not None:
            groups[h].append(idx)
    drop, conflicts = set(), 0
    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        kinds = {items[i][0].startswith("real") for i in idxs}
        if len(kinds) > 1:                                       # same picture as human AND as AI: label is unreliable
            drop.update(idxs)
            conflicts += 1
        else:
            drop.update(idxs[1:])                                # keep the first copy only
    kept = [it for i, it in enumerate(items) if i not in drop]
    return kept, f"removed {len(drop)} duplicate images ({conflicts} picture(s) were labelled both human and AI -> all copies removed)"


def split_items(items, fractions, group_regex, seed):
    """-> {path: split}. Per source random split, or (with group_regex) group-wise so related files stay together."""
    f_train, f_val, f_test = [x / sum(fractions) for x in fractions]
    result = {}
    if group_regex:
        rx = re.compile(group_regex)
        for source, path in items:
            stem = os.path.splitext(os.path.basename(path))[0]
            m = rx.search(stem)
            key = (m.group(1) if m.groups() else m.group(0)) if m else f"{source}/{path}"
            u = int(hashlib.md5(f"{seed}:{key}".encode()).hexdigest(), 16) % 100000 / 100000
            result[path] = "train" if u < f_train else "validation" if u < f_train + f_val else "test"
        return result
    rng = random.Random(seed)
    by_source = defaultdict(list)
    for source, path in items:
        by_source[source].append(path)
    for source, paths in by_source.items():
        paths = sorted(paths)
        rng.shuffle(paths)
        n_val, n_test = round(len(paths) * f_val), round(len(paths) * f_test)
        for i, p in enumerate(paths):
            result[p] = "validation" if i < n_val else "test" if i < n_val + n_test else "train"
    return result


# ----------------------------------------------------------------------------- writing
def write_one(job):
    src, dst, max_side, fmt, quality, mode = job
    try:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.exists(dst):
            return 1                                              # already written (re-run after an interruption)
        with Image.open(lp(src)) as im:
            too_big = bool(max_side) and max(im.size) > max_side
            if fmt == "keep" and not too_big:                     # untouched file: plain copy / move / link
                if mode == "move":
                    shutil.move(lp(src), lp(dst))
                elif mode == "link":
                    try:
                        os.link(lp(src), lp(dst))
                    except OSError:
                        shutil.copy2(lp(src), lp(dst))
                else:
                    shutil.copy2(lp(src), lp(dst))
                return 1
            img = im.convert("RGB")
        if too_big:
            s = max_side / max(img.size)
            img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.LANCZOS)
        if dst.lower().endswith((".jpg", ".jpeg")):
            img.save(lp(dst), "JPEG", quality=quality)
        else:
            img.save(lp(dst))
        return 1
    except Exception as e:
        print(f"[skipped] {src}: {e}")
        return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", required=True, help="name of the new folder inside datasets/ (e.g. oil_painting)")
    ap.add_argument("--real", action="append", metavar="NAME=FOLDER", help="human-drawn images (repeatable)")
    ap.add_argument("--ai", action="append", metavar="NAME=FOLDER", help="AI-generated images (repeatable)")
    ap.add_argument("--datasets_dir", default=DATASETS_DIR)
    ap.add_argument("--split", type=float, nargs=3, default=[0.8, 0.1, 0.1], metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--group_regex", default=None)
    ap.add_argument("--dedupe", choices=["exact", "visual", "none"], default="exact")
    ap.add_argument("--max_per_source", type=int, default=0)
    ap.add_argument("--balance", action="store_true")
    ap.add_argument("--max_side", type=int, default=0, help="shrink images whose longer side is bigger (0 = keep size)")
    ap.add_argument("--format", choices=["keep", "jpg", "png"], default="keep")
    ap.add_argument("--quality", type=int, default=95, help="JPEG quality when images are written as JPEG")
    ap.add_argument("--mode", choices=["copy", "move", "link"], default="copy")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--force", action="store_true", help="write into a domain folder that already contains images")
    a = ap.parse_args()

    if not re.fullmatch(DOMAIN_NAME_RULE, a.domain):
        raise SystemExit("--domain: use letters, digits, '_' or '-' only.")
    sources = parse_sources(a.real, "real") + parse_sources(a.ai, "ai")          # real sources first = dedupe priority
    if not any(n.startswith("real") for n, _ in sources) or all(n.startswith("real") for n, _ in sources):
        raise SystemExit("Give at least one --real and at least one --ai source.")
    if len({n for n, _ in sources}) != len(sources):
        raise SystemExit("Two sources have the same name.")
    out_root = os.path.join(a.datasets_dir, a.domain)
    if not a.force and not a.dry_run and os.path.isdir(os.path.join(out_root, "train")) and \
            any(os.scandir(os.path.join(out_root, "train"))):
        raise SystemExit(f"{out_root} already contains data. Use a new --domain name, delete it, or add --force.")

    items = []
    for name, folder in sources:
        found = list_images(folder)
        print(f"{name:26s}{len(found):9d} images   <- {folder}")
        if not found:
            raise SystemExit(f"No images found in {folder}")
        items += [(name, p) for p in found]

    items, note = dedupe(items, a.dedupe, a.workers)
    print(note)
    rng = random.Random(a.seed)
    per_source = defaultdict(list)
    for s, p in items:
        per_source[s].append(p)
    if a.max_per_source:
        for s in per_source:
            if len(per_source[s]) > a.max_per_source:
                per_source[s] = rng.sample(per_source[s], a.max_per_source)
    if a.balance:
        real_n = sum(len(v) for s, v in per_source.items() if s.startswith("real"))
        ai_n = sum(len(v) for s, v in per_source.items() if not s.startswith("real"))
        for is_real in (True, False):
            group = {s: len(v) for s, v in per_source.items() if s.startswith("real") == is_real}
            quota = waterfill(group, min(real_n, ai_n))
            for s, q in quota.items():
                if q < len(per_source[s]):
                    per_source[s] = rng.sample(per_source[s], q)
    items = [(s, p) for s in per_source for p in sorted(per_source[s])]
    split_of = split_items(items, a.split, a.group_regex, a.seed)

    jobs, rows, counter = [], [], Counter()
    for s, p in items:
        split = split_of[p]
        counter[(s, split)] += 1
        ext = ".jpg" if a.format == "jpg" else ".png" if a.format == "png" else os.path.splitext(p)[1].lower()
        name = f"{s}_{sum(c for (src, _), c in counter.items() if src == s):07d}{ext}"
        dst = os.path.join(out_root, split, s, name)
        jobs.append((p, dst, a.max_side, a.format, a.quality, a.mode))
        rows.append([os.path.relpath(dst, out_root), p, s, split])

    print(f"\ndatasets/{a.domain}/\n{'':26s}" + "".join(f"{s:>12s}" for s in SPLITS))
    for s in per_source:
        print(f"{s:26s}" + "".join(f"{counter[(s, sp)]:12d}" for sp in SPLITS))
    empty = [(s, sp) for s in per_source for sp in SPLITS if counter[(s, sp)] == 0]
    if empty:
        print(f"[!] These source/split combinations would be EMPTY (too few images?): {empty}")
    if a.dry_run:
        print("\n--dry_run: nothing was written. Remove --dry_run to build the domain.")
        return
    if empty:
        raise SystemExit("Fix the empty splits first (more images, a different --split, or no --group_regex).")

    with Pool(a.workers) as pool:
        done = sum(tqdm(pool.imap_unordered(write_one, jobs, chunksize=32), total=len(jobs), desc="writing"))
    os.makedirs(out_root, exist_ok=True)
    with open(os.path.join(out_root, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "original", "source", "split"])
        w.writerows(rows)
    print(f"\nDone: {done}/{len(jobs)} files written to {out_root}  (list: manifest.csv)")
    print(f"Next:  python check_dataset.py --domain {a.domain} --dupes")


if __name__ == "__main__":
    main()
