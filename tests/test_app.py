from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from propertyvision.pipeline import PropertyAnalyzer

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def app(monkeypatch, tmp_path):
    import streamlit

    streamlit.cache_resource.clear()
    monkeypatch.setenv("PROPERTYVISION_EVALUATION", str(tmp_path / "none.json"))
    return AppTest.from_file(APP, default_timeout=60)


def use_models(monkeypatch, folder):
    defaults = (folder / "clip", folder / "segformer", None)
    monkeypatch.setattr(PropertyAnalyzer.from_pretrained.__func__, "__defaults__", defaults)


def photo():
    pixels = np.random.default_rng(0).integers(0, 255, (60, 80, 3), dtype=np.uint8)
    return cv2.imencode(".png", pixels)[1].tobytes()


def test_opens_without_models(app):
    app.run()
    assert not app.exception
    assert "Upload one or more" in app.info[0].value


def test_missing_models_show_an_error(app, monkeypatch, tmp_path):
    use_models(monkeypatch, tmp_path)
    app.run()
    app.file_uploader[0].set_value([("room.png", photo(), "image/png")]).run()
    assert not app.exception
    assert "models can't be loaded" in app.error[0].value


def test_upload_shows_results_and_reports_bad_files(app, monkeypatch, model_folder):
    use_models(monkeypatch, model_folder)
    app.run()
    app.file_uploader[0].set_value(
        [("room.png", photo(), "image/png"), ("bad.png", b"nope", "image/png")]
    ).run()
    assert not app.exception
    assert [m.label for m in app.metric] == ["Room", "Flooring", "Brightness"]
    assert app.error[0].value.startswith("bad.png")
