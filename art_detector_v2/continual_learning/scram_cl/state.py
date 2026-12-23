"""Everything the learner needs to continue later, in ONE folder (keep it, attach it to the next notebook):

    cl_state/
      state.json                  which labels were learned, in what order, and the results after each
      final_model.pth             the model   (previous_model.pth = one step back)
      memory/E001_<label>.zip     replay images of each experience
      eval/E001_<label>.zip       test images of each experience (to measure forgetting)
      real_reservoir.zip          human-made images for future experiences

Images are zipped because Kaggle limits how many files a notebook may output."""
import json
import os
import shutil
import zipfile
from pathlib import Path


class Store:
    def __init__(self, root, scratch):
        self.root, self.scratch = Path(root), Path(scratch)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "state.json"
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {
            "frozen": None, "data_settings": None, "experiences": [], "history": [], "real_use": {}}

    def save(self):
        tmp = self.root / "state.tmp"
        tmp.write_text(json.dumps(self.data))
        os.replace(tmp, self.path)

    @property
    def labels(self):
        return [e["label"] for e in self.data["experiences"]]

    # ------------------------------------------------------------------ image archives
    def pack(self, rel, groups):
        """groups: {folder inside the zip: [file paths]}"""
        out = self.root / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
            for folder, paths in groups.items():
                for p in paths:
                    z.write(p, f"{folder}/{Path(p).name}")
        os.replace(tmp, out)
        shutil.rmtree(self._folder(rel), ignore_errors=True)

    def _folder(self, rel):
        return self.scratch / rel.replace("/", "_")[:-4]

    def unpack(self, rel):
        """-> {folder inside the zip: [file paths]}"""
        zpath = self.root / rel
        if not zpath.exists():
            return {}
        dest = self._folder(rel)
        stamp = dest / ".stamp"
        key = f"{zpath.stat().st_size}-{zpath.stat().st_mtime_ns}"
        if not stamp.exists() or stamp.read_text() != key:
            shutil.rmtree(dest, ignore_errors=True)
            with zipfile.ZipFile(zpath) as z:
                z.extractall(dest)
            dest.mkdir(parents=True, exist_ok=True)
            stamp.write_text(key)
        return {d.name: sorted(str(p) for p in d.iterdir()) for d in sorted(dest.iterdir()) if d.is_dir()}
