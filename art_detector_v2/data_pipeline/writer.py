"""Splits (80/10/10), resizes and writes images to  prepared/<split>/<label>/  (taken from the v2 notebook)."""
import csv
import hashlib
import posixpath
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import art_datasets as ad

from . import settings as S
from .helpers import harmonize_bytes


def save_structure(key, lines):
    out = S.OUT / "structures" / f"{key}_structure.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    print("\n".join(lines[:22]) + ("\n..." if len(lines) > 22 else ""))
    print(f"(full listing: {out})")


def tree_lines(key, names):
    """tree /F /a style listing, kept short: folders with image counts and 3 example files each."""
    total, examples = Counter(), defaultdict(list)
    for n in names:
        parts = n.split("/")[:-1]
        for i in range(len(parts) + 1):
            total[tuple(parts[:i])] += 1
        if len(examples[tuple(parts)]) < 3:
            examples[tuple(parts)].append(posixpath.basename(n))
    lines = [f"{key}: {len(names)} images"]
    for d in sorted(total):
        if d:
            lines.append(f"{'|   ' * (len(d) - 1)}+---{d[-1]}/  ({total[d]} images)")
        lines += [f"{'|   ' * len(d)}{f}" for f in examples.get(d, [])]
    return lines


class Writer:
    """Splits, harmonizes and writes one dataset's images, a few threads at a time."""

    def __init__(self, src):
        self.src, self.rows, self.pending = src, [], []
        self.pool = ThreadPoolExecutor(8)

    def _write(self, get_bytes, dst_stem, ext):
        try:
            data = get_bytes()
            if S.HARMONIZE:
                data, ext = harmonize_bytes(data), ".jpg"
            dst = dst_stem.with_suffix(ext)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
            return dst
        except Exception:
            return None                                   # unreadable image: leave it out

    def add(self, uid, cls, get_bytes, ext=".png"):
        key = self.src["key"]
        split = ad.split_of(f"{key}:{uid}", S.SEED)          # same image -> same split, every run
        stem = S.DATA / split / cls / f"{key}_{hashlib.sha1(uid.encode()).hexdigest()[:12]}"
        self.pending.append((split, cls, uid, self.pool.submit(self._write, get_bytes, stem, ext.lower())))
        if len(self.pending) >= 1000:
            self.flush()

    def flush(self):
        for split, cls, uid, job in self.pending:
            dst = job.result()
            if dst:
                self.rows.append((split, cls, dst.name, uid))
        self.pending = []
        print(f"  {len(self.rows)} images written", flush=True)

    def finish(self):
        self.flush()
        self.pool.shutdown()
        if not self.rows:
            raise RuntimeError("no images were written")
        key = self.src["key"]
        with open(S.META / f"{key}.csv", "w", newline="") as fh:     # also marks this dataset as done
            w = csv.writer(fh)
            w.writerow(["split", "class", "file", "source_id"])
            w.writerows(self.rows)
        counts = Counter((s, c) for s, c, _, _ in self.rows)
        print(f"{'class':<28}{'train':>8}{'val':>8}{'test':>8}")
        for c in sorted({c for _, c in counts}):
            print(f"{c:<28}{counts[('train', c)]:>8}{counts[('validation', c)]:>8}{counts[('test', c)]:>8}")


def manifest(key):
    with open(S.META / f"{key}.csv") as fh:
        return list(csv.DictReader(fh))
