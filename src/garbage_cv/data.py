"""Pixel deduplication, stratified 70/15/15 split, and manifest-backed datasets."""
import argparse
import hashlib
from collections import Counter
from pathlib import Path
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
from garbage_cv.common import ROOT, write_json

__all__ = ["prepare", "split_records", "ImageRecords"]
CLASSES = {
    "trashnet": ["cardboard", "glass", "metal", "paper", "plastic", "trash"],
    "realwaste": ["Cardboard", "Food Organics", "Glass", "Metal", "Miscellaneous Trash",
                  "Paper", "Plastic", "Textile Trash", "Vegetation"],
}

def split_records(records, seed=42):
    labels = [r["label"] for r in records]
    train, holdout = train_test_split(records, test_size=0.30, random_state=seed, stratify=labels)
    val, test = train_test_split(holdout, test_size=0.5, random_state=seed,
                                 stratify=[r["label"] for r in holdout])
    return {"train": train, "val": val, "test": test}

def prepare(name, seed=42):
    base = ROOT / "data" / "raw" / name
    records, seen, duplicates, conflicts, invalid = [], {}, [], [], []
    classes = CLASSES[name]
    for path in sorted(base.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        if "__MACOSX" in path.parts or path.name.startswith("._"):
            continue
        if path.parent.name not in classes:
            continue
        label = classes.index(path.parent.name)
        try:
            with Image.open(path) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
                digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
        except (OSError, ValueError) as error:
            invalid.append({"path": str(path), "error": str(error)})
            continue
        item = {"path": path.relative_to(ROOT).as_posix(), "label": label, "pixel_sha256": digest}
        if digest in seen:
            duplicates.append(item)
            if seen[digest]["label"] != label:
                conflicts.append([seen[digest], item])
        else:
            seen[digest] = item
            records.append(item)
    blocked = {a["pixel_sha256"] for a,b in conflicts}
    records = [r for r in records if r["pixel_sha256"] not in blocked]
    audit = {"raw_decoded": len(seen)+len(duplicates), "excluded_conflict_groups":len(blocked),"dataset": name, "unique_images": len(records), "duplicates": duplicates,
             "label_conflicts": conflicts, "invalid": invalid,
             "counts": {classes[k]: v for k, v in Counter(r["label"] for r in records).items()}}
    write_json(ROOT / "data" / "manifests" / f"{name}_audit.json", audit)
    if invalid:
        raise ValueError("Resolve corrupt images / duplicate label conflicts before splitting; see audit")
    if set(r["label"] for r in records) != set(range(len(classes))):
        raise ValueError("Missing classes: check archive extraction")
    parts = split_records(records, seed)
    manifest = {"dataset": name, "seed": seed, "classes": classes, "splits": parts,
                "policy": "70/15/15 stratified; exclude cross-label pixel duplicates and collapse within-label duplicates"}
    output = ROOT / "data" / "manifests" / f"{name}.json"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite fixed split: {output}")
    write_json(output, manifest)
    print(name, {k: len(v) for k, v in parts.items()}, flush=True)

class ImageRecords:
    def __init__(self, records, transform):
        self.records, self.transform = records, transform
    def __len__(self):
        return len(self.records)
    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(ROOT / record["path"]) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            tensor = self.transform(image)
        return tensor, record["label"], record["path"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs="+", choices=list(CLASSES))
    args = parser.parse_args()
    for name in args.datasets:
        prepare(name)