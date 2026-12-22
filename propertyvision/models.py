"""Load the pretrained CLIP and SegFormer models with Hugging Face Transformers.

Weights are downloaded on first use and then read from the local cache.
"""

import torch
from PIL import Image
from transformers import (
    CLIPModel,
    CLIPProcessor,
    SegformerForSemanticSegmentation,
    SegformerImageProcessor,
)

CLIP_MODEL = "openai/clip-vit-base-patch32"
SEGFORMER_MODEL = "nvidia/segformer-b0-finetuned-ade-512-512"


class ClipClassifier:
    """Zero-shot image classification against text prompts."""

    def __init__(self, name=CLIP_MODEL, device="cpu"):
        self.device = device
        self.model = CLIPModel.from_pretrained(name).to(device).eval()
        self.processor = CLIPProcessor.from_pretrained(name)
        self._text_cache = {}

    @torch.inference_mode()
    def _text_features(self, prompts):
        """One unit vector per label, averaged over that label's prompts."""
        key = tuple((label, tuple(texts)) for label, texts in prompts.items())
        if key not in self._text_cache:
            vectors = []
            for texts in prompts.values():
                tokens = self.processor(text=list(texts), padding=True, return_tensors="pt")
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
        pixels = self.processor(
            images=[Image.fromarray(image) for image in images], return_tensors="pt"
        )["pixel_values"].to(self.device)
        output = self.model.vision_model(pixel_values=pixels)
        features = self.model.visual_projection(output.pooler_output)
        features = torch.nn.functional.normalize(features, dim=-1)
        logits = self.model.logit_scale.exp() * features @ text.T
        return [dict(zip(prompts, row)) for row in logits.softmax(dim=-1).cpu().tolist()]


class Segmenter:
    """SegFormer semantic segmentation with ADE20K labels."""

    def __init__(self, name=SEGFORMER_MODEL, device="cpu"):
        self.device = device
        self.model = SegformerForSemanticSegmentation.from_pretrained(name).to(device).eval()
        self.processor = SegformerImageProcessor.from_pretrained(name)
        self.labels = {int(i): name for i, name in self.model.config.id2label.items()}

    @torch.inference_mode()
    def segment(self, image):
        """Return an array of label ids with the same height and width as `image`."""
        inputs = self.processor(images=Image.fromarray(image), return_tensors="pt")
        logits = self.model(pixel_values=inputs["pixel_values"].to(self.device)).logits
        logits = torch.nn.functional.interpolate(
            logits, size=image.shape[:2], mode="bilinear", align_corners=False
        )
        return logits.argmax(dim=1)[0].cpu().numpy()
