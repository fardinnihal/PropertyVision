"""Streamlit dashboard: streamlit run app.py"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from propertyvision.models import ModelFilesError
from propertyvision.pipeline import PropertyAnalyzer, to_json
from propertyvision.preprocess import decode_image

EVALUATION_FILE = Path(
    os.environ.get("PROPERTYVISION_EVALUATION", "outputs/evaluation.json")
)
HIGHLIGHT = np.array([42, 120, 214])


@st.cache_resource(show_spinner="Loading CLIP and SegFormer…")
def get_analyzer():
    return PropertyAnalyzer.from_local_models()


def analyze_upload(analyzer, upload):
    """Analyse an upload once per session, even as widgets rerun the script."""
    data = upload.getvalue()
    key = (upload.name, hashlib.sha256(data).hexdigest())
    cache = st.session_state.setdefault("analyses", {})
    if key not in cache:
        image = decode_image(data)
        with st.spinner(f"Analysing {upload.name}…"):
            cache[key] = (image, *analyzer.analyze(image, upload.name))
    return cache[key]


def percent_table(rows, name, value):
    frame = pd.DataFrame(rows, columns=[name, value])
    frame[value] *= 100
    st.dataframe(
        frame,
        hide_index=True,
        width="stretch",
        column_config={
            value: st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100)
        },
    )


def highlight(image, selected):
    """Fade the photo and tint the selected pixels."""
    faded = image * 0.45 + 255 * 0.55
    faded[selected] = image[selected] * 0.5 + HIGHLIGHT * 0.5
    return faded.astype(np.uint8)


def show_result(image, result, mask, labels, key):
    room, flooring, brightness = result["room"], result["flooring"], result["brightness"]
    left, right = st.columns([3, 2])
    with left:
        options = ["None"] + [feature["label"] for feature in result["features"]]
        choice = st.selectbox("Highlight a feature", options, key=f"feature-{key}")
        if choice != "None":
            ids = [i for i, name in labels.items() if name == choice]
            image = highlight(image, np.isin(mask, ids))
        st.image(image, width="stretch")
    with right:
        st.metric("Room", room["label"].capitalize())
        st.caption(f"CLIP confidence {room['confidence']:.0%}")
        if flooring:
            st.metric("Flooring", flooring["label"].capitalize())
            st.caption(f"CLIP confidence {flooring['confidence']:.0%}")
        else:
            st.metric("Flooring", "Not assessed")
            st.caption("The photo is outdoors or shows too little floor.")
        st.metric("Brightness", brightness["level"].capitalize())
        st.caption(f"Mean lightness {brightness['mean_lightness']:.0f} out of 100")

    rooms, features, floors = st.tabs(["Room scores", "Features", "Flooring scores"])
    with rooms:
        percent_table(room["scores"].items(), "Room", "Confidence")
    with features:
        percent_table(
            [(f["label"], f["coverage"]) for f in result["features"]], "Feature", "Share of photo"
        )
    with floors:
        if flooring:
            percent_table(flooring["scores"].items(), "Flooring", "Confidence")
        else:
            st.write("No flooring scores for this photo.")


def analyze_page():
    uploads = st.file_uploader(
        "Property photos", type=["jpg", "jpeg", "png"], accept_multiple_files=True
    )
    if not uploads:
        st.info("Upload one or more property photos to begin.")
        return
    try:
        analyzer = get_analyzer()
    except ModelFilesError as error:
        st.error(f"The models can't be loaded. {error}")
        return

    analyses = []
    for upload in uploads:
        try:
            analyses.append(analyze_upload(analyzer, upload))
        except ValueError as error:
            st.error(f"{upload.name}: {error}")
    if not analyses:
        return

    results = [result for _, result, _ in analyses]
    st.download_button(
        "Download results as JSON", to_json(results), "propertyvision-results.json",
        "application/json",
    )
    for index, (image, result, mask) in enumerate(analyses):
        with st.expander(result["image"], expanded=index == 0):
            show_result(image, result, mask, analyzer.segmenter.labels, index)


def performance_page():
    if not EVALUATION_FILE.is_file():
        st.info("No evaluation yet. Run `python -m propertyvision evaluate` to create one.")
        return
    report = json.loads(EVALUATION_FILE.read_text(encoding="utf-8"))
    st.write(
        f"Room classification on {report['images']} REI images from the "
        f"{report['split']} split. REI has no labels for flooring, features or "
        "brightness, so those are not scored."
    )
    accuracy, f1 = st.columns(2)
    accuracy.metric("Accuracy", f"{report['accuracy']:.1%}")
    f1.metric("Macro F1", f"{report['macro_f1']:.1%}")
    st.subheader("By room")
    st.dataframe(pd.DataFrame(report["per_class"]).T, width="stretch")
    st.subheader("Confusion matrix")
    st.caption("Rows are the true room, columns the predicted room.")
    st.dataframe(
        pd.DataFrame(
            report["confusion_matrix"], index=report["labels"], columns=report["labels"]
        ),
        width="stretch",
    )


st.set_page_config(page_title="PropertyVision", layout="wide")
st.title("PropertyVision")
analyze_tab, performance_tab = st.tabs(["Analyse photos", "Model performance"])
with analyze_tab:
    analyze_page()
with performance_tab:
    performance_page()
