"""Run every analysis step on an image and combine the results."""

import json
from pathlib import Path

import numpy as np
import torch

from .brightness import analyze_brightness
from .models import ClipClassifier, Segmenter, models_dir

ROOM_PROMPTS = {
    "backyard": ["a photo of the backyard of a house", "a photo of a patio or garden behind a house"],
    "bathroom": ["a photo of a bathroom"],
    "bedroom": ["a photo of a bedroom"],
    "front yard": ["a photo of the front of a house", "a street view of a house and its front yard"],
    "kitchen": ["a photo of a kitchen"],
    "living room": ["a photo of a living room"],
}
OUTDOOR_ROOMS = {"backyard", "front yard"}

FLOORING_PROMPTS = {
    "hardwood": ["a photo of a hardwood floor", "wooden floorboards"],
    "tile": ["a photo of a tiled floor", "ceramic floor tiles"],
    "carpet": ["a photo of a carpeted floor", "wall-to-wall carpet"],
    "stone": ["a photo of a stone or marble floor"],
    "concrete": ["a photo of a concrete floor"],
}

MIN_FEATURE_COVERAGE = 0.01
MIN_FLOOR_COVERAGE = 0.03


def ranked(scores):
    """Summarise a {label: probability} dict, best label first."""
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return {
        "label": ordered[0][0],
        "confidence": round(ordered[0][1], 4),
        "scores": {label: round(score, 4) for label, score in ordered},
    }


def feature_coverage(mask, labels):
    """List the segmented features covering at least 1% of the image."""
    ids, counts = np.unique(mask, return_counts=True)
    found = [
        {"label": labels[int(i)], "coverage": round(float(count / mask.size), 4)}
        for i, count in zip(ids, counts)
        if count / mask.size >= MIN_FEATURE_COVERAGE
    ]
    return sorted(found, key=lambda feature: feature["coverage"], reverse=True)


def crop_floor(image, floor):
    """Crop to the floor, painting everything else with the floor's mean colour."""
    rows, columns = np.flatnonzero(floor.any(axis=1)), np.flatnonzero(floor.any(axis=0))
    area = np.s_[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
    crop, inside = image[area].copy(), floor[area]
    crop[~inside] = crop[inside].mean(axis=0).astype(np.uint8)
    return crop


class PropertyAnalyzer:
    def __init__(self, clip, segmenter):
        self.clip = clip
        self.segmenter = segmenter

    @classmethod
    def from_local_models(cls, folder=None, device=None):
        folder = Path(folder) if folder else models_dir()
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        return cls(
            ClipClassifier(folder / "clip", device), Segmenter(folder / "segformer", device)
        )

    def analyze(self, image, name):
        """Return (result, mask). `result` is ready to be written as JSON."""
        room = ranked(self.clip.classify([image], ROOM_PROMPTS)[0])
        mask = self.segmenter.segment(image)
        height, width = image.shape[:2]
        result = {
            "image": name,
            "width": width,
            "height": height,
            "room": room,
            "features": feature_coverage(mask, self.segmenter.labels),
            "flooring": self._flooring(image, mask, room["label"]),
            "brightness": analyze_brightness(image),
        }
        return result, mask

    def _flooring(self, image, mask, room):
        """Classify the floor, or return None outdoors or when little floor shows."""
        floor_ids = [i for i, name in self.segmenter.labels.items() if name == "floor"]
        floor = np.isin(mask, floor_ids)
        coverage = float(floor.mean())
        if room in OUTDOOR_ROOMS or coverage < MIN_FLOOR_COVERAGE:
            return None
        scores = self.clip.classify([crop_floor(image, floor)], FLOORING_PROMPTS)[0]
        return {**ranked(scores), "floor_coverage": round(coverage, 4)}


def to_json(results):
    return json.dumps({"results": results}, indent=2, ensure_ascii=False)
