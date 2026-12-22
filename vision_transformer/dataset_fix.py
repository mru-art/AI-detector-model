import os, shutil
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))          # the vision_transformer folder
DATASETS = os.path.join(os.path.dirname(HERE), "datasets")
SRC = os.path.join(DATASETS, "watercolor_painting_dataset")
DST = os.path.join(DATASETS, "watercolor_jpg")

for split in ("train", "validation", "test"):
    for src_name in ("real_images", "ai_images"):
        s, d = os.path.join(SRC, split, src_name), os.path.join(DST, split, src_name)
        os.makedirs(d, exist_ok=True)
        files = os.listdir(s)
        for i, f in enumerate(files):
            if src_name == "ai_images":
                out = os.path.join(d, os.path.splitext(f)[0] + ".jpg")
                if not os.path.exists(out):                  # lets you re-run after an interruption
                    Image.open(os.path.join(s, f)).convert("RGB").save(out, quality=95)
            else:
                out = os.path.join(d, f)
                if not os.path.exists(out):
                    shutil.copy2(os.path.join(s, f), out)
            if i % 2000 == 0:
                print(split, src_name, f"{i}/{len(files)}")
print("Done ->", DST)