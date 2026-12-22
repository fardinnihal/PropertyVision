"""Load CLIP and SegFormer from local folders. Nothing is downloaded."""

import json
import os
from pathlib import Path

import torch
from PIL import Image
from transformers import (
    AutoTokenizer,
    CLIPImageProcessor,
    CLIPModel,
    SegformerForSemanticSegmentation,
    SegformerImageProcessor,
)

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


class ModelFilesError(RuntimeError):
    """The local model files are missing or are for the wrong model."""


def models_dir():
    return Path(os.environ.get("PROPERTYVISION_MODELS_DIR", DEFAULT_MODELS_DIR))


def check_model_folder(folder, model_type, extra_files=()):
    folder = Path(folder)
    required = ("config.json", "preprocessor_config.json", *extra_files)
    missing = [name for name in required if not (folder / name).is_file()]
    if not any((folder / name).is_file() for name in WEIGHT_FILES):
        missing.append(" or ".join(WEIGHT_FILES))
    if missing:
        raise ModelFilesError(f"{folder} is missing: {', '.join(missing)}. See models/README.md.")
    found = json.loads((folder / "config.json").read_text(encoding="utf-8")).get("model_type")
    if found != model_type:
        raise ModelFilesError(f"{folder} holds a '{found}' model, but '{model_type}' is needed.")


class ClipClassifier:
    """Zero-shot image classification against text prompts."""

    def __init__(self, folder, device="cpu"):
        check_model_folder(folder, "clip", extra_files=("tokenizer.json",))
        self.device = device
        self.model = CLIPModel.from_pretrained(folder, local_files_only=True).to(device).eval()
        self.image_processor = CLIPImageProcessor.from_pretrained(folder, local_files_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self._text_cache = {}

    @torch.inference_mode()
    def _text_features(self, prompts):
        """One unit vector per label, averaged over that label's prompts."""
        key = tuple((label, tuple(texts)) for label, texts in prompts.items())
        if key not in self._text_cache:
            vectors = []
            for texts in prompts.values():
                tokens = self.tokenizer(list(texts), padding=True, return_tensors="pt")
                output = self.model.text_model(
                    input_ids=tokens["input_ids"].to(self.device),
                    attention_mask=tokens["attention_mask"].to(self.device),
                )
                features = self.model.text_projection(output.pooler_output)
                mean = torch.nn.functional.normalize(features, dim=-1).mean(dim=0)
                vectors.append(torch.nn.functional.normalize(mean, dim=-1))
            self._text_cache[key] = torch.stack(vectors)
        return self._text_cache[key]

    @torch.inference_mode()
    def classify(self, images, prompts):
        """Return one {label: probability} dict per image."""
        text = self._text_features(prompts)
        pixels = self.image_processor(
            images=[Image.fromarray(image) for image in images], return_tensors="pt"
        )["pixel_values"].to(self.device)
        output = self.model.vision_model(pixel_values=pixels)
        features = self.model.visual_projection(output.pooler_output)
        features = torch.nn.functional.normalize(features, dim=-1)
        logits = self.model.logit_scale.exp() * features @ text.T
        return [dict(zip(prompts, row)) for row in logits.softmax(dim=-1).cpu().tolist()]


class Segmenter:
    """SegFormer semantic segmentation with ADE20K labels."""

    def __init__(self, folder, device="cpu"):
        check_model_folder(folder, "segformer")
        self.device = device
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            folder, local_files_only=True
        ).to(device).eval()
        self.processor = SegformerImageProcessor.from_pretrained(folder, local_files_only=True)
        self.labels = {int(i): name for i, name in self.model.config.id2label.items()}
        if "floor" not in self.labels.values():
            raise ModelFilesError(
                f"{folder} has no 'floor' class. Use a SegFormer checkpoint fine-tuned on ADE20K."
            )

    @torch.inference_mode()
    def segment(self, image):
        """Return an array of label ids with the same height and width as `image`."""
        inputs = self.processor(images=Image.fromarray(image), return_tensors="pt")
        logits = self.model(pixel_values=inputs["pixel_values"].to(self.device)).logits
        logits = torch.nn.functional.interpolate(
            logits, size=image.shape[:2], mode="bilinear", align_corners=False
        )
        return logits.argmax(dim=1)[0].cpu().numpy()
