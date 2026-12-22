import zipfile
from collections import Counter

import cv2
import numpy as np

from propertyvision import dataset


def write_image(path, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.random.default_rng(seed).integers(0, 255, (12, 16, 3), dtype=np.uint8)
    cv2.imwrite(str(path), pixels)


def test_scan_labels_images_and_skips_duplicates_and_broken_files(tmp_path):
    write_image(tmp_path / "livingRoom/a.png", 1)
    write_image(tmp_path / "livingRoom/b.png", 1)
    write_image(tmp_path / "other/c.png", 2)
    (tmp_path / "livingRoom/broken.jpg").write_bytes(b"not an image")

    records, skipped = dataset.scan(tmp_path)

    assert [(r["path"], r["label"]) for r in records] == [("livingRoom/a.png", "living room")]
    assert sorted(skipped) == [
        ("livingRoom/b.png", "duplicate"),
        ("livingRoom/broken.jpg", "unreadable"),
    ]


def test_split_is_stratified_repeatable_and_keeps_groups_together():
    records = [
        {"path": f"{label}/{i}", "label": label, "group": f"{label}-{i // 2}"}
        for label in ("kitchen", "bedroom")
        for i in range(200)
    ]
    rows = dataset.split(records, seed=1)

    assert len(rows) == 400
    assert rows == dataset.split(records, seed=1)
    for label in ("kitchen", "bedroom"):
        counts = Counter(r["split"] for r in rows if r["label"] == label)
        assert abs(counts["train"] - 140) <= 2
        assert abs(counts["val"] - 30) <= 2
        assert abs(counts["test"] - 30) <= 2
    split_of = {r["path"]: r["split"] for r in rows}
    assert all(split_of[f"kitchen/{i}"] == split_of[f"kitchen/{i + 1}"] for i in range(0, 200, 2))


def test_extract_takes_only_class_images(tmp_path):
    archive = tmp_path / "rei.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("kitchen/a.jpg", b"x")
        handle.writestr("README.docx", b"x")
        handle.writestr("kitchen/run.py", b"x")
    dataset.extract(archive, tmp_path / "out")
    files = [p.relative_to(tmp_path / "out").as_posix()
             for p in (tmp_path / "out").rglob("*") if p.is_file()]
    assert files == ["kitchen/a.jpg"]


def test_manifest_round_trip(tmp_path):
    rows = [
        {"path": "kitchen/a (1).jpg", "label": "kitchen", "split": "test"},
        {"path": "kitchen/b.jpg", "label": "kitchen", "split": "train"},
    ]
    dataset.write_manifest(rows, tmp_path / "splits.csv")
    assert dataset.read_manifest(tmp_path / "splits.csv", "test") == rows[:1]
