"""Export images of a Hugging Face dataset (or of downloaded .parquet files) into a plain folder, optionally filtered.
This is step 1 for datasets such as WikiArt, OpenBrush-75K or StyleBreeder; build_domain.py is step 2.

Needs the extra package:   pip install datasets

  1) LOOK at the columns first (downloads only a few rows):
       python hf_export.py huggan/wikiart --info
  2) export what belongs to ONE domain:
       python hf_export.py huggan/wikiart --out D:\\raw\\wikiart_sketch --where genre=sketch_and_study --max 15000
       python hf_export.py jaddai/openbrush-75k --out D:\\raw\\openbrush_landscape --where genre=landscape --max 8000
       python hf_export.py stylebreeder/stylebreeder --config 2M_sample --out D:\\raw\\sb_oil ^
             --contains prompt="oil painting" --max 20000
       python hf_export.py D:\\downloads\\stylebreeder_parquet --out D:\\raw\\sb_anime --contains prompt=anime --max 20000

Filters (use the column names that --info shows; they can be repeated and are combined with AND)
  --where    COL=VALUE     column equals VALUE (class-label columns are compared by their NAME, e.g. genre=portrait)
  --contains COL=TEXT      text column contains TEXT (case-insensitive), e.g. prompt="watercolor"
  --exclude  COL=TEXT      text column must NOT contain TEXT, e.g. prompt="photo"
  --lt / --gt COL=NUMBER   numeric column smaller / bigger than NUMBER (e.g. an NSFW score: --lt nsfw=0.2)

The first argument is a Hub name (huggan/wikiart) or a folder with .parquet files. Datasets are streamed: only what is
needed is downloaded. --shuffle_buffer mixes the stream so --max does not just take the first (often sorted) rows.
Images are written exactly as stored (no re-compression) unless --max_side / --format change them.
Check the dataset's licence before you use it (WikiArt: non-commercial research only)."""
import argparse
import glob
import io
import os

from PIL import Image
from tqdm import tqdm

from data_tools import lp

Image.MAX_IMAGE_PIXELS = None


def load(source, config, split):
    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit("This script needs the Hugging Face 'datasets' package:  pip install datasets")
    if os.path.isdir(source):
        files = glob.glob(os.path.join(source, "**", "*.parquet"), recursive=True)
        if not files:
            raise SystemExit(f"No .parquet files found in {source}")
        return load_dataset("parquet", data_files=sorted(files), split="train", streaming=True)
    return load_dataset(source, config, split=split, streaming=True)


def split_pairs(pairs, flag):
    out = []
    for p in pairs or []:
        if "=" not in p:
            raise SystemExit(f"{flag} expects COL=VALUE, got '{p}'")
        out.append(tuple(p.split("=", 1)))
    return out


def make_filter(args, class_names):
    where, contains = split_pairs(args.where, "--where"), split_pairs(args.contains, "--contains")
    exclude, lt, gt = split_pairs(args.exclude, "--exclude"), split_pairs(args.lt, "--lt"), split_pairs(args.gt, "--gt")

    def label(row, col):
        v = row.get(col)
        return class_names[col][v] if col in class_names and isinstance(v, int) else v

    def keep(row):
        for col, val in where:
            if str(label(row, col)) != val:
                return False
        for col, txt in contains:
            if txt.lower() not in str(label(row, col)).lower():
                return False
        for col, txt in exclude:
            if txt.lower() in str(label(row, col)).lower():
                return False
        for col, num in lt:
            if row.get(col) is None or not float(row[col]) < float(num):
                return False
        for col, num in gt:
            if row.get(col) is None or not float(row[col]) > float(num):
                return False
        return True
    return keep


def image_bytes(value):
    """HF image cell -> (bytes, PIL format) for both decoded ({'bytes':..} / PIL) cells."""
    if isinstance(value, dict) and value.get("bytes"):
        raw = value["bytes"]
    elif isinstance(value, Image.Image):
        buf = io.BytesIO()
        value.convert("RGB").save(buf, "PNG")
        raw = buf.getvalue()
    else:
        return None
    return raw


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="Hub dataset name (e.g. huggan/wikiart) or a folder with .parquet files")
    ap.add_argument("--config", default=None, help="dataset configuration / subset name (e.g. 2M_sample)")
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", default=None, help="folder to write the images to")
    ap.add_argument("--image_col", default="image")
    ap.add_argument("--where", action="append", metavar="COL=VALUE")
    ap.add_argument("--contains", action="append", metavar="COL=TEXT")
    ap.add_argument("--exclude", action="append", metavar="COL=TEXT")
    ap.add_argument("--lt", action="append", metavar="COL=NUMBER")
    ap.add_argument("--gt", action="append", metavar="COL=NUMBER")
    ap.add_argument("--max", type=int, default=0, help="stop after this many exported images (0 = all that match)")
    ap.add_argument("--shuffle_buffer", type=int, default=10000, help="0 = keep the dataset's order")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_side", type=int, default=0, help="shrink bigger images (re-encodes them)")
    ap.add_argument("--format", choices=["keep", "jpg", "png"], default="keep")
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--info", action="store_true", help="only print the columns and 3 example rows, then exit")
    a = ap.parse_args()

    ds = load(a.source, a.config, a.split)
    from datasets import ClassLabel, Image as HFImage
    class_names = {c: f.names for c, f in (ds.features or {}).items() if isinstance(f, ClassLabel)}
    if a.image_col in (ds.features or {}):
        ds = ds.cast_column(a.image_col, HFImage(decode=False))          # raw bytes: no decoding, no re-compression

    if a.info:
        print("Columns:")
        for c, f in (ds.features or {}).items():
            extra = f"  ({len(class_names[c])} classes, e.g. {class_names[c][:6]})" if c in class_names else ""
            print(f"  {c}: {f}{extra}")
        print("\nFirst 3 rows (image column hidden):")
        for i, row in zip(range(3), ds):
            print({k: (class_names[k][v] if k in class_names and isinstance(v, int) else str(v)[:80]) for k, v in row.items() if k != a.image_col})
        return
    if not a.out:
        raise SystemExit("--out FOLDER is required (or use --info).")

    keep = make_filter(a, class_names)
    if a.shuffle_buffer:
        ds = ds.shuffle(seed=a.seed, buffer_size=a.shuffle_buffer)
    os.makedirs(a.out, exist_ok=True)
    n = seen = 0
    bar = tqdm(desc="exported", unit="img")
    for row in ds:
        seen += 1
        if not keep(row):
            continue
        raw = image_bytes(row.get(a.image_col))
        if raw is None:
            continue
        try:
            with Image.open(io.BytesIO(raw)) as im:
                fmt = (im.format or "PNG").lower()
                big = a.max_side and max(im.size) > a.max_side
                if a.format == "keep" and not big:
                    ext = ".jpg" if fmt in ("jpeg", "jpg") else "." + fmt
                    with open(lp(os.path.join(a.out, f"{n:08d}{ext}")), "wb") as f:
                        f.write(raw)
                else:
                    img = im.convert("RGB")
                    if big:
                        s = a.max_side / max(img.size)
                        img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.LANCZOS)
                    as_jpg = a.format == "jpg" or (a.format == "keep" and fmt in ("jpeg", "jpg"))
                    path = os.path.join(a.out, f"{n:08d}{'.jpg' if as_jpg else '.png'}")
                    img.save(lp(path), "JPEG", quality=a.quality) if as_jpg else img.save(lp(path))
        except Exception as e:
            print(f"[skipped a row: {e}]")
            continue
        n += 1
        bar.update(1)
        if a.max and n >= a.max:
            break
    bar.close()
    print(f"\nExported {n} images (looked at {seen} rows) to {a.out}")
    if n == 0:
        print("Nothing matched: run with --info to see the real column names and values, and check your filters.")


if __name__ == "__main__":
    main()
