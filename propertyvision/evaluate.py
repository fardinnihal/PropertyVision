"""Measure room classification against the REI labels.

REI only labels the room type, so flooring, segmentation and brightness have no
ground truth here and are not scored.
"""

from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from .dataset import read_manifest
from .pipeline import ROOM_PROMPTS
from .preprocess import load_image


def score(actual, predicted):
    labels = list(ROOM_PROMPTS)
    report = classification_report(
        actual, predicted, labels=labels, output_dict=True, zero_division=0
    )
    return {
        "images": len(actual),
        "accuracy": round(float(accuracy_score(actual, predicted)), 4),
        "macro_f1": round(report["macro avg"]["f1-score"], 4),
        "per_class": {
            label: {
                "precision": round(report[label]["precision"], 4),
                "recall": round(report[label]["recall"], 4),
                "f1": round(report[label]["f1-score"], 4),
                "images": int(report[label]["support"]),
            }
            for label in labels
        },
        "labels": labels,
        "confusion_matrix": confusion_matrix(actual, predicted, labels=labels).tolist(),
    }


def evaluate_rooms(clip, manifest, image_root, split_name="test", batch_size=32):
    rows = read_manifest(manifest, split_name)
    if not rows:
        raise ValueError(f"No '{split_name}' images are listed in {manifest}.")
    predicted = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        images = [load_image(Path(image_root) / row["path"]) for row in batch]
        for scores in clip.classify(images, ROOM_PROMPTS):
            predicted.append(max(scores, key=scores.get))
    actual = [row["label"] for row in rows]
    errors = [
        {"path": row["path"], "actual": row["label"], "predicted": guess}
        for row, guess in zip(rows, predicted)
        if row["label"] != guess
    ]
    return {"split": split_name, **score(actual, predicted), "errors": errors}
