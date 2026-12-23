"""Reads what you put in dataset/ :

    dataset/real/<any name>/       every image is human-made
    dataset/ai/<generator>/        every image is AI-generated; label ai_<generator>
    dataset/mixed/<name>/          both kinds: told apart by folder names, or by a parquet file's label column

Inside those folders: images in any sub-folders, and/or .zip, .tar, .parquet files (no need to unpack).
Each folder is split 80/10/10 and resized into prepared/. A folder is redone only when its files change."""
import json
import posixpath
import random
import shutil
import tarfile
import threading
import zipfile
from collections import defaultdict
from pathlib import Path

import art_datasets as ad

from . import settings as S
from .helpers import is_image, sig_of, slug
from .writer import Writer, manifest, save_structure, tree_lines

SPLITS = ("train", "validation", "test")
KINDS = ("real", "ai", "mixed")
_local = threading.local()


def ai_label(name):
    """'Flux 2' or 'ai_flux_2' -> 'ai_flux_2'. A label never starts with 'real' (that means human-made)."""
    s = slug(name)
    return "ai_" + slug(s[3:]) if s.startswith("ai_") else "ai_" + s


def _source(kind, name, path):
    key = f"{kind[0]}_{slug(name)[:22]}_{sig_of(kind, name)}"
    return {"kind": kind, "name": name, "path": path, "key": key}


def find_sources():
    """One source per folder under dataset/real, dataset/ai and dataset/mixed."""
    out = []
    for kind in KINDS:
        root = S.DATASET / kind
        if not root.is_dir():
            continue
        loose = [p for p in root.iterdir() if p.is_file() and not p.name.startswith(".")
                 and (is_image(p.name) or p.suffix.lower() in (".zip", ".tar", ".parquet"))]
        if loose and kind != "real":
            raise RuntimeError(f"Files directly in {root}: put them in a sub-folder "
                               f"({'named after the generator' if kind == 'ai' else 'one per dataset'}).")
        if loose:
            out.append(_source(kind, "loose", root))
        out += [_source(kind, d.name, d) for d in sorted(root.iterdir()) if d.is_dir() and not d.name.startswith(".")]
    return out


def _files(src):
    if src["name"] == "loose" and src["path"].name == "real":
        return sorted(p for p in src["path"].iterdir() if p.is_file())
    return sorted(p for p in src["path"].rglob("*") if p.is_file())


def _signature(src):
    files = [(p.relative_to(src["path"]).as_posix(), p.stat().st_size) for p in _files(src)]
    return sig_of(files, S.MAX_PER_CLASS, S.HARMONIZE, S.MAX_SIDE, S.SEED)


def _class_of(src, rel):
    """Label of an image from the folder it came from (None = can't tell)."""
    if src["kind"] == "real":
        return "real"
    if src["kind"] == "ai":
        return ai_label(src["name"])
    lab = ad.label_from_path(Path(rel))
    return None if lab is None else ("real" if lab == "human" else ai_label(src["name"]))


def _pick(columns, wanted):
    low = {c.lower(): c for c in columns}
    return next((low[w] for w in wanted if w in low), None)


def _real_or_fake(v, names):
    if v is None:
        return None
    if isinstance(v, int) and names and 0 <= v < len(names):
        v = names[v]
    s = str(v).strip().lower()
    if s in ("real", "human", "0", "false", "authentic"):
        return "real"
    if s in ("fake", "ai", "1", "true", "generated", "synthetic"):
        return "fake"
    return None


def _parquet_rows(src, path, rel):
    """-> (image column, [(label or None, row group, row in the group)])"""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    cols = pf.schema_arrow.names
    try:
        features = json.loads(pf.schema_arrow.metadata[b"huggingface"])["info"]["features"]
    except Exception:
        features = {}
    image = next((c for c, f in features.items() if isinstance(f, dict) and f.get("_type") == "Image"), None)
    image = image or _pick(cols, ["image", "jpg", "jpeg", "png", "webp", "img", "jpg_0"])
    if not image:
        raise RuntimeError(f"{rel}: no image column; columns are {cols}")
    label = model = None
    if src["kind"] == "mixed":
        label = _pick(cols, ["label", "class", "is_ai", "is_fake", "target"])
        model = _pick(cols, ["model", "generator", "model_name"])
        if not label:
            raise RuntimeError(f"{rel}: no real/fake column. Put this dataset under dataset/real/ or dataset/ai/ instead.")
    names = features.get(label, {}).get("names") if label else None
    meta = pf.read(columns=[c for c in (label, model) if c]).to_pydict() if label else {}
    out = []
    for g in range(pf.num_row_groups):
        start = sum(pf.metadata.row_group(i).num_rows for i in range(g))
        for j in range(pf.metadata.row_group(g).num_rows):
            if src["kind"] != "mixed":
                cls = _class_of(src, rel)
            else:
                lab = _real_or_fake(meta[label][start + j], names)
                gen = meta[model][start + j] if model else None
                cls = None if lab is None else "real" if lab == "real" else ai_label(gen if gen else src["name"])
            out.append((cls, g, j))
    return image, out


def _scan(src):
    """Every image in the source: (label, unique name, how to get it)."""
    items = []
    for p in _files(src):
        rel = p.relative_to(src["path"]).as_posix()
        ext = p.suffix.lower()
        if ext == ".zip":
            with zipfile.ZipFile(p) as z:
                for m in z.namelist():
                    if is_image(m):
                        items.append((_class_of(src, f"{rel[:-4]}/{m}"), f"{rel}/{m}", ("zip", p, m)))
        elif ext == ".tar":
            with tarfile.open(p) as tf:
                for m in tf:
                    if m.isfile() and is_image(m.name):
                        items.append((_class_of(src, f"{rel[:-4]}/{m.name}"), f"{rel}/{m.name}", ("tar", p, m.name)))
        elif ext == ".parquet":
            column, rows = _parquet_rows(src, p, rel)
            items += [(cls, f"{rel}#{g}:{j}", ("parquet", p, (column, g, j))) for cls, g, j in rows]
        elif is_image(p.name):
            items.append((_class_of(src, rel), rel, ("file", p, None)))
    return items


def _zip_get(path, member):
    def get():
        zs = _local.__dict__.setdefault("zips", {})
        if path not in zs:
            zs[path] = zipfile.ZipFile(path)
        return zs[path].read(member)
    return get


def _write(src, chosen):
    """chosen: [(label, unique name, locator)] -> prepared/<split>/<label>/"""
    w = Writer(src)
    tars, parquets = defaultdict(dict), defaultdict(lambda: defaultdict(list))
    for cls, uid, (how, path, extra) in chosen:
        if how == "file":
            w.add(uid, cls, path.read_bytes, path.suffix)
        elif how == "zip":
            w.add(uid, cls, _zip_get(path, extra), posixpath.splitext(extra)[1])
        elif how == "tar":
            tars[path][extra] = (cls, uid)
        else:
            column, group, row = extra
            parquets[path][(column, group)].append((row, cls, uid))
    for path, wanted in tars.items():                      # read each tar once, front to back
        with tarfile.open(path) as tf:
            for m in tf:
                if m.name in wanted:
                    cls, uid = wanted[m.name]
                    data = tf.extractfile(m).read()
                    w.add(uid, cls, (lambda d=data: d), posixpath.splitext(m.name)[1])
    for path, groups in parquets.items():
        import pyarrow as pa
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        for (column, group), rows in groups.items():
            values = pf.read_row_group(group, columns=[column]).column(column)
            for value, (_, cls, uid) in zip(values.take(pa.array([r for r, _, _ in rows])).to_pylist(), rows):
                data = value.get("bytes") if isinstance(value, dict) else value
                if data:
                    w.add(uid, cls, (lambda d=data: d), ".png")
            w.flush()                                      # keeps memory flat
    w.finish()


def _forget(key):
    for p in S.DATA.glob(f"*/*/{key}_*"):
        p.unlink()
    for suffix in (".csv", ".sig"):
        (S.META / f"{key}{suffix}").unlink(missing_ok=True)


def prepare_source(src):
    sig, stamp = _signature(src), S.META / f"{src['key']}.sig"
    if (S.META / f"{src['key']}.csv").exists() and stamp.exists() and stamp.read_text() == sig:
        print(f"✓ dataset/{src['kind']}/{src['name']}: ready")
        return
    _forget(src["key"])
    print(f"\n==================== dataset/{src['kind']}/{src['name']} ====================")
    items = _scan(src)
    if not items:
        raise RuntimeError("no images found")
    save_structure(src["key"], tree_lines(src["key"], [uid.replace("#", "/") for _, uid, _ in items]))
    by_class = defaultdict(list)
    for item in items:
        if item[0]:
            by_class[item[0]].append(item)
    skipped = len(items) - sum(map(len, by_class.values()))
    if skipped:
        print(f"⚠️  {skipped} images skipped: can't tell if they are AI or human (name their folders ai/ or real/).")
    rng, chosen = random.Random(S.SEED), []
    for cls, lst in sorted(by_class.items()):
        lst = sorted(lst, key=lambda e: e[1])
        if len(lst) > S.MAX_PER_CLASS:
            lst = sorted(rng.sample(lst, S.MAX_PER_CLASS), key=lambda e: e[1])
        print(f"  {len(lst)} '{cls}' images")
        chosen += lst
    _write(src, chosen)
    stamp.write_text(sig)


def prepare(only=None):
    """Prepare every folder in dataset/ (or only the named ones). -> [(source, labels it holds)]"""
    sources = find_sources()
    if only is None:                                       # folders you deleted leave prepared/ too
        for csv_file in S.META.glob("*.csv"):
            if csv_file.stem not in {s["key"] for s in sources}:
                _forget(csv_file.stem)
    else:
        sources = [s for s in sources if s["name"] in only or f"{s['kind']}/{s['name']}" in only]
        if not sources:
            raise RuntimeError(f"No folder called {only} under {S.DATASET}/ai, /real or /mixed")
    if not sources:
        raise RuntimeError(f"Nothing to read in {S.DATASET}. Put images in dataset/real/<name>/ and dataset/ai/<generator>/.")
    out, failed = [], []
    for src in sources:
        try:
            prepare_source(src)
            out.append((src, sorted({r["class"] for r in manifest(src["key"])})))
        except Exception as e:
            failed.append(f"{src['kind']}/{src['name']}: {type(e).__name__}: {e}")
            _forget(src["key"])
    if failed:                                             # never train on less than you asked for, silently
        raise RuntimeError("Could not read:\n  " + "\n  ".join(failed))
    shutil.rmtree(S.DATA / "_excluded", ignore_errors=True)
    for d in S.DATA.glob("*/*"):
        if d.parent.name in SPLITS and d.is_dir() and not any(d.iterdir()):
            d.rmdir()
    return out


def count(split, cls):
    d = S.DATA / split / cls
    return sum(1 for _ in d.iterdir()) if d.is_dir() else 0


def summary():
    """Print the label table. -> labels in prepared/"""
    classes = sorted({p.name for s in SPLITS for p in (S.DATA / s).glob("*") if p.is_dir()})
    print(f"\n{'label':<32}{'train':>8}{'val':>8}{'test':>8}")
    for c in classes:
        print(f"{c:<32}{count('train', c):>8}{count('validation', c):>8}{count('test', c):>8}")
    return classes
