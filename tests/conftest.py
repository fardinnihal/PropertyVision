"""Tiny randomly initialised models, so tests need neither weights nor a network.

They exercise loading, shapes and wiring. Their predictions are meaningless.
"""

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import (
    CLIPConfig,
    CLIPImageProcessor,
    CLIPModel,
    CLIPProcessor,
    PreTrainedTokenizerFast,
    SegformerConfig,
    SegformerForSemanticSegmentation,
    SegformerImageProcessor,
)

from propertyvision.pipeline import FLOORING_PROMPTS, ROOM_PROMPTS


@pytest.fixture(scope="session")
def model_folder(tmp_path_factory):
    torch.manual_seed(0)
    folder = tmp_path_factory.mktemp("models")

    prompts = [*ROOM_PROMPTS.values(), *FLOORING_PROMPTS.values()]
    words = sorted({word for texts in prompts for text in texts for word in text.split()})
    vocab = {token: i for i, token in enumerate(["<pad>", "<unk>", "<s>", "</s>", *words])}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 2), ("</s>", 3)]
    )
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="<pad>", unk_token="<unk>",
        bos_token="<s>", eos_token="</s>",
    )
    small = {"hidden_size": 16, "intermediate_size": 16, "num_hidden_layers": 1,
             "num_attention_heads": 2}
    CLIPModel(
        CLIPConfig(
            text_config={**small, "vocab_size": len(vocab), "max_position_embeddings": 32,
                         "pad_token_id": 0, "bos_token_id": 2, "eos_token_id": 3},
            vision_config={**small, "image_size": 32, "patch_size": 16},
            projection_dim=8,
        )
    ).save_pretrained(folder / "clip")
    image_processor = CLIPImageProcessor(
        size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32}
    )
    CLIPProcessor(image_processor, fast_tokenizer).save_pretrained(folder / "clip")

    names = ["wall", "floor", "window"]
    SegformerForSemanticSegmentation(
        SegformerConfig(
            depths=[1, 1, 1, 1], hidden_sizes=[8, 8, 8, 8], decoder_hidden_size=8,
            num_attention_heads=[1, 1, 1, 1],
            id2label=dict(enumerate(names)), label2id={n: i for i, n in enumerate(names)},
        )
    ).save_pretrained(folder / "segformer")
    SegformerImageProcessor(size={"height": 64, "width": 64}).save_pretrained(
        folder / "segformer"
    )
    return folder
