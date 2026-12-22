import json

import cv2
import numpy as np
import pytest

from propertyvision.brightness import analyze_brightness
from propertyvision.evaluate import evaluate_rooms, score
from propertyvision.models import ClipClassifier, ModelFilesError, Segmenter
from propertyvision.pipeline import PropertyAnalyzer, crop_floor, feature_coverage, to_json
from propertyvision.preprocess import decode_image


class FakeClip:
    """Returns the first label unless told otherwise, and records its inputs."""

    def __init__(self, room):
        self.room, self.calls = room, []

    def classify(self, images, prompts):
        self.calls.append(images)
        top = self.room if self.room in prompts else next(iter(prompts))
        return [{label: 0.9 if label == top else 0.1 for label in prompts} for _ in images]


class FakeSegmenter:
    labels = {0: "wall", 1: "floor"}

    def __init__(self, floor_rows):
        self.floor_rows = floor_rows

    def segment(self, image):
        mask = np.zeros(image.shape[:2], dtype=int)
        mask[mask.shape[0] - self.floor_rows :] = 1
        return mask


def solid(value, height=100, width=80):
    return np.full((height, width, 3), value, dtype=np.uint8)


def test_decode_returns_rgb_and_limits_size():
    red = np.zeros((300, 600, 3), dtype=np.uint8)
    red[:] = (0, 0, 255)  # OpenCV writes BGR
    image = decode_image(cv2.imencode(".png", red)[1].tobytes(), max_side=200)
    assert image.shape == (100, 200, 3)
    assert image[0, 0].tolist() == [255, 0, 0]


@pytest.mark.parametrize("data", [b"", b"not an image"])
def test_decode_rejects_non_images(data):
    with pytest.raises(ValueError):
        decode_image(data)


@pytest.mark.parametrize("value, level", [(20, "dark"), (128, "balanced"), (240, "bright")])
def test_brightness_levels(value, level):
    assert analyze_brightness(solid(value))["level"] == level


def test_feature_coverage_sorts_and_drops_specks():
    mask = np.zeros((100, 100), dtype=int)
    mask[:30] = 1
    mask[99, 99] = 2
    labels = {0: "wall", 1: "floor", 2: "lamp"}
    assert feature_coverage(mask, labels) == [
        {"label": "wall", "coverage": 0.6999},
        {"label": "floor", "coverage": 0.3},
    ]


def test_crop_floor_removes_everything_but_the_floor():
    image = solid(200)
    floor = np.zeros((100, 80), dtype=bool)
    floor[60:, 10:50] = True
    floor[60:70, 10:20] = False
    image[floor] = 90
    crop = crop_floor(image, floor)
    assert crop.shape == (40, 40, 3)
    assert (crop == 90).all()


@pytest.mark.parametrize(
    "room, floor_rows, assessed",
    [("kitchen", 40, True), ("kitchen", 1, False), ("backyard", 40, False)],
)
def test_flooring_needs_an_indoor_room_and_visible_floor(room, floor_rows, assessed):
    clip = FakeClip(room)
    analyzer = PropertyAnalyzer(clip, FakeSegmenter(floor_rows))
    result, _ = analyzer.analyze(solid(128), "a.jpg")
    assert result["room"]["label"] == room
    assert (result["flooring"] is not None) == assessed
    if assessed:
        assert clip.calls[1][0].shape == (40, 80, 3)
        assert result["flooring"]["floor_coverage"] == 0.4


def test_local_models_run_end_to_end_and_export_json(model_folder):
    analyzer = PropertyAnalyzer.from_local_models(model_folder, device="cpu")
    image = np.random.default_rng(0).integers(0, 255, (90, 120, 3), dtype=np.uint8)
    result, mask = analyzer.analyze(image, "küche.jpg")
    assert mask.shape == (90, 120)
    assert sum(result["room"]["scores"].values()) == pytest.approx(1, abs=0.001)
    assert json.loads(to_json([result]))["results"][0]["image"] == "küche.jpg"


def test_missing_and_mismatched_model_files_are_explained(model_folder, tmp_path):
    with pytest.raises(ModelFilesError, match="config.json"):
        ClipClassifier(tmp_path)
    with pytest.raises(ModelFilesError, match="'clip' model"):
        Segmenter(model_folder / "clip")


def test_score():
    report = score(["kitchen", "kitchen", "bedroom", "bathroom"],
                   ["kitchen", "bedroom", "bedroom", "bathroom"])
    assert report["accuracy"] == 0.75
    assert report["per_class"]["kitchen"]["recall"] == 0.5
    kitchen, bedroom = report["labels"].index("kitchen"), report["labels"].index("bedroom")
    assert report["confusion_matrix"][kitchen][bedroom] == 1


def test_evaluate_rooms_uses_the_requested_split(tmp_path):
    for name in ("a", "b", "c"):
        cv2.imwrite(str(tmp_path / f"{name}.png"), solid(100))
    (tmp_path / "splits.csv").write_text(
        "path,label,split\na.png,kitchen,test\nb.png,bedroom,test\nc.png,kitchen,train\n"
    )
    report = evaluate_rooms(FakeClip("kitchen"), tmp_path / "splits.csv", tmp_path, batch_size=1)
    assert (report["images"], report["accuracy"]) == (2, 0.5)
    assert report["errors"] == [{"path": "b.png", "actual": "bedroom", "predicted": "kitchen"}]
