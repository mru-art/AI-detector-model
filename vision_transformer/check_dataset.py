"""Sanity-check a domain folder BEFORE training, and warn about shortcuts the model could exploit.

   python check_dataset.py                          the DOMAIN set in config.py
   python check_dataset.py --domain sketch
   python check_dataset.py --all                    every domain folder inside datasets/
   python check_dataset.py --domain sketch --dupes  also look for duplicate images (slow: opens every image once)

What it checks: folder layout, images per source and split, file formats and sizes (a model can "cheat" if all human
images are JPEG and all AI images PNG, or if they differ in size), class balance and - with --dupes - the same
picture sitting in two splits (which makes test results look better than they are)."""
import argparse
import os
import random
from collections import Counter, defaultdict
from multiprocessing import Pool

from PIL import Image
from tqdm import tqdm

from config import DATASETS_DIR, DOMAIN, list_domains
from data_tools import dhash
from dataset import DatasetError, SPLIT_DIRS, find_split_dir, inspect_domain, scan_split
from labels import is_real_source

HERE = os.path.dirname(os.path.abspath(__file__))


def find_duplicates(domain, root, workers):
    """-> number of duplicate groups that sit in different splits (leakage)."""
    items = []                                                   # (split, source, path)
    for split in SPLIT_DIRS:
        names, samples = scan_split(find_split_dir(root, split))
        items += [(split, names[i], p) for p, i in samples]
    with Pool(workers) as pool:
        hashes = list(tqdm(pool.imap(dhash, [p for _, _, p in items], chunksize=64), total=len(items), desc="hashing"))
    groups = defaultdict(list)
    for item, h in zip(items, hashes):
        if h is not None:
            groups[h].append(item)
    dup_groups = [g for g in groups.values() if len(g) > 1]
    cross_split = [g for g in dup_groups if len({s for s, _, _ in g}) > 1]
    mixed_label = [g for g in dup_groups if len({is_real_source(n) for _, n, _ in g}) > 1]
    print(f"\nDuplicate check ({len(items)} images): {len(dup_groups)} groups of identical-looking images")
    print(f"  across different splits (LEAKAGE - fix this): {len(cross_split)} groups")
    print(f"  same picture labelled both human and AI:       {len(mixed_label)} groups")
    if dup_groups:
        report = os.path.join(HERE, f"duplicates_{domain}.txt")
        with open(report, "w", encoding="utf-8") as f:
            for g in sorted(dup_groups, key=lambda g: -len(g)):
                f.write("\n".join(f"{s}\t{n}\t{p}" for s, n, p in g) + "\n\n")
        print(f"  full list written to {report}")
        for g in (cross_split or dup_groups)[:3]:
            print("  e.g. " + "  ==  ".join(f"{s}/{n}/{os.path.basename(p)}" for s, n, p in g[:3]))
    if cross_split:
        print("  -> Delete the copies from validation/ and test/ (keep them in train/), or re-split. "
              "Typical cause: two datasets that contain the same artworks (for example WikiArt and a dataset built from it).")
    print("  (only identical-looking copies are found, not slightly different crops of the same picture)")
    return len(cross_split)


def check_domain(domain, datasets_dir, samples, dupes, workers):
    root = os.path.join(datasets_dir, domain)
    print(f"\n{'=' * 78}\nDOMAIN: {domain}   ({root})\n{'=' * 78}")
    info = inspect_domain(root, list_domains(datasets_dir))
    names, counts = info["sources"], info["counts"]
    print(f"{'source folder':28s}{'train':>9s}{'validation':>12s}{'test':>9s}")
    for n in names:
        print(f"{n:28s}{counts['train'][n]:9d}{counts['val'][n]:12d}{counts['test'][n]:9d}   "
              f"({'human' if is_real_source(n) else 'AI'})")

    n_real = sum(c for n, c in counts["train"].items() if is_real_source(n))
    n_ai = sum(c for n, c in counts["train"].items() if not is_real_source(n))
    print(f"\ntrain: {n_real} human-drawn vs {n_ai} AI images (ratio AI/human = {n_ai / max(n_real, 1):.2f})")
    if max(n_real, n_ai) > 3 * min(n_real, n_ai):
        print("[!] Very unbalanced. Training uses class weights, but a more balanced set (or --max_per_class) is safer.")

    train_names, train_samples = scan_split(find_split_dir(root, "train"))
    rng = random.Random(0)
    print("\nImage properties (sampled from train):")
    summary = {}
    for ci, name in enumerate(train_names):
        files = [p for p, i in train_samples if i == ci]
        rng.shuffle(files)
        sizes, fmts = [], Counter()
        for p in files[:samples]:
            try:
                with Image.open(p) as im:
                    sizes.append(im.size)
                    fmts[im.format] += 1
            except Exception as e:
                print(f"  unreadable: {p} ({e})")
        top = Counter(sizes).most_common(2)
        print(f"  {name:26s} formats={dict(fmts)}  common sizes={top}")
        summary[name] = (set(fmts), {s for s, _ in Counter(sizes).most_common(5)})

    reals = [n for n in train_names if is_real_source(n)]
    ais = [n for n in train_names if n not in reals]
    real_fmts = set().union(*[summary[n][0] for n in reals])
    real_sizes = set().union(*[summary[n][1] for n in reals])
    fake_fmts = set().union(*[summary[n][0] for n in ais])
    fake_sizes = set().union(*[summary[n][1] for n in ais])
    if not (real_fmts & fake_fmts):
        print("\n[!] File format alone separates real from AI images -> a model can cheat on it. "
              "The default 'crop' preprocessing + random JPEG augmentation reduces this; "
              "build_domain.py --format jpg removes it completely.")
    if not (real_sizes & fake_sizes):
        print("[!] Image resolution alone separates real from AI images. The default 'crop' mode keeps native pixels "
              "(the resolution shortcut stays partly available); 'resize' hides it but also hides generator artefacts. "
              "build_domain.py --max_side can bring both classes to a similar size.")
    leaked = find_duplicates(domain, root, workers) if dupes else 0
    print("\nDataset layout OK." + (" BUT fix the leakage reported above before training." if leaked else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", default=DOMAIN)
    ap.add_argument("--all", action="store_true", help="check every domain folder inside datasets/")
    ap.add_argument("--datasets_dir", default=DATASETS_DIR)
    ap.add_argument("--samples", type=int, default=150, help="images inspected per source folder (train split)")
    ap.add_argument("--dupes", action="store_true", help="also search for duplicate images / leakage (slow)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()

    domains = list_domains(a.datasets_dir) if a.all else [a.domain]
    problems = 0
    for d in domains:
        try:
            check_domain(d, a.datasets_dir, a.samples, a.dupes, a.workers)
        except DatasetError as e:
            problems += 1
            print(f"\n[{d}] NOT READY:\n{e}")
    if a.all and not domains:
        print(f"No domain folders found in {a.datasets_dir}")
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
