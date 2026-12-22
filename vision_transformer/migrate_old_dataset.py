"""One-time helper: move the OLD single-folder dataset (art_dataset/{train,validation,test}/real_artbench, ai_ld_artbench,
real_anime, ...) into the new per-domain layout datasets/<domain>/{train,validation,test}/<source>.

Edit the settings below, run it once with DRY_RUN = True (only prints), then with DRY_RUN = False.
  MODE = "move": the folders are moved (instant on the same drive, no extra disk space; the old folder is left empty-ish)
  MODE = "copy": the folders are copied (needs the disk space twice; the old dataset stays untouched)"""
import os
import shutil

from config import DATASETS_DIR
from data_tools import SPLITS, lp

OLD_DIR = r"C:\7th_sem_project\art_dataset"           # the old dataset folder (contains train/ validation/ test/)
NEW_DATASETS_DIR = DATASETS_DIR                        # datasets/ next to vision_transformer/
# new domain name -> source folders of the old dataset that go into it
GROUPS = {
    "paintings": ["real_artbench", "ai_ld_artbench", "ai_sd_artbench"],
    "anime":     ["real_anime", "ai_inpaint_anime", "ai_t2i_anime"],
}
MODE = "move"          # "move" or "copy"
DRY_RUN = True

ALIASES = {"train": ["train"], "validation": ["validation", "val", "valid"], "test": ["test"]}


def old_split_dir(split):
    for n in ALIASES[split]:
        p = os.path.join(OLD_DIR, n)
        if os.path.isdir(p):
            return p
    return None


def main():
    if not os.path.isdir(OLD_DIR):
        raise SystemExit(f"OLD_DIR not found: {OLD_DIR}")
    grouped = {s for g in GROUPS.values() for s in g}
    for split in SPLITS:
        d = old_split_dir(split)
        if d is None:
            raise SystemExit(f"No '{split}' folder in {OLD_DIR}")
        extra = [n for n in os.listdir(d) if os.path.isdir(os.path.join(d, n)) and n not in grouped]
        if extra:
            print(f"[!] {split}: source folders not listed in GROUPS (left where they are): {extra}")
    moved = 0
    for domain, sources in GROUPS.items():
        for split in SPLITS:
            for src in sources:
                s = os.path.join(old_split_dir(split), src)
                d = os.path.join(NEW_DATASETS_DIR, domain, split, src)
                if not os.path.isdir(s):
                    print(f"[missing] {s}")
                    continue
                if os.path.exists(d):
                    print(f"[exists, skipped] {d}")
                    continue
                print(f"{MODE:5s} {s}\n   -> {d}")
                moved += 1
                if DRY_RUN:
                    continue
                os.makedirs(os.path.dirname(d), exist_ok=True)
                if MODE == "move":
                    shutil.move(lp(s), lp(d))
                else:
                    shutil.copytree(lp(s), lp(d))
    print(f"\n{'(dry run) would handle' if DRY_RUN else 'Handled'} {moved} folders."
          + (" Set DRY_RUN = False to do it." if DRY_RUN else "\nNext:  python check_dataset.py --all"))


if __name__ == "__main__":
    main()
