# PropertyVision — Real Estate Image Analysis Tool

PropertyVision looks at a property photo and reports:

- **Room type**, using zero-shot CLIP
- **Visible features** such as windows, cabinets and beds, using SegFormer (ADE20K)
- **Flooring material**, using CLIP on the floor area that SegFormer finds
- **Brightness**, using OpenCV

Results appear in a Streamlit dashboard and export as JSON.

## Set up

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The first run downloads these pretrained models from Hugging Face and caches them:

- `openai/clip-vit-base-patch32`
- `nvidia/segformer-b0-finetuned-ade-512-512`

## Split the dataset and evaluate

Unzip the REI dataset to `Downloads/REI-Dataset` in your home folder, or pass
another folder with `--data`.

```bash
# Write data/splits.csv (70% train, 15% val, 15% test)
python -m propertyvision prepare

# Score room classification and write outputs/evaluation.json
python -m propertyvision evaluate
```

## Run the dashboard

```bash
streamlit run app.py
```

The "Model performance" tab shows the evaluation results.

## Export JSON from the command line

```bash
python -m propertyvision analyze photo1.jpg photo2.jpg -o outputs/results.json
```

CLIP is used as pretrained, so nothing is trained on the train split. Use `val`
when adjusting the prompts in `propertyvision/pipeline.py`, and keep `test` for
the final score.

## What is and isn't measured

REI labels only the room type. Flooring, features and brightness have no ground
truth in it, so they are reported but not scored. The brightness levels are
rule-of-thumb cut-offs. A CLIP confidence is a relative score among the listed
labels, not a calibrated probability.

## Test

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use tiny random models, so they need neither the weights nor the dataset.

## Dataset licence

The REI dataset accompanies Bappy et al., *Real Estate Image Classification*, WACV
2017. Its terms allow research use only and forbid commercial use, public display
and copying, so its images are not in this repository.
