"""Extract the REI dataset and split it into train, validation and test sets."""

import csv
import hashlib
import random
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2

from .preprocess import load_image

# Folder name in the REI archive -> label used throughout the project.
CLASS_FOLDERS = {
    "backyard": "backyard",
    "bathroom": "bathroom",
    "bedroom": "bedroom",
    "frontyard": "front yard",
    "kitchen": "kitchen",
    "livingRoom": "living room",
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}


def extract(zip_path, destination):
    """Extract only the images in the known class folders."""
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            path = Path(member.filename)
            if path.parent.name in CLASS_FOLDERS and path.suffix.lower() in IMAGE_SUFFIXES:
                archive.extract(member, destination)


def difference_hash(image):
    """A 64-bit perceptual hash that survives re-encoding and resizing."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).tobytes()


def scan(root):
    """Return (records, skipped), where records are unique readable images.

    Byte-identical copies are dropped. `group` is shared by near-duplicates so
    that the split can keep them on the same side.
    """
    root = Path(root)
    records, skipped, seen = [], [], set()
    for path in sorted(root.rglob("*")):
        if path.parent.name not in CLASS_FOLDERS or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        relative = path.relative_to(root).as_posix()
        digest = hashlib.sha256(path.read_bytes()).digest()
        if digest in seen:
            skipped.append((relative, "duplicate"))
            continue
        seen.add(digest)
        try:
            image = load_image(path)
        except ValueError:
            skipped.append((relative, "unreadable"))
            continue
        records.append(
            {
                "path": relative,
                "label": CLASS_FOLDERS[path.parent.name],
                "group": difference_hash(image),
            }
        )
    return records, skipped


def split(records, seed=42):
    """Assign a split to each record, stratified by label and grouped by hash."""
    by_group = defaultdict(list)
    for record in records:
        by_group[record["group"]].append(record)

    by_label = defaultdict(list)
    for group in by_group.values():
        by_label[group[0]["label"]].append(group)

    rng = random.Random(seed)
    result = []
    for label in sorted(by_label):
        groups = by_label[label]
        rng.shuffle(groups)
        total = sum(len(group) for group in groups)
        train_end = SPLITS["train"] * total
        val_end = train_end + SPLITS["val"] * total
        assigned = 0
        for group in groups:
            name = "train" if assigned < train_end else "val" if assigned < val_end else "test"
            assigned += len(group)
            result += [{"path": r["path"], "label": r["label"], "split": name} for r in group]
    return sorted(result, key=lambda r: r["path"])


def write_manifest(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "label", "split"])
        writer.writeheader()
        writer.writerows(rows)


def read_manifest(path, split_name):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle) if row["split"] == split_name]
