# Pretrained models

Weights are not committed. Put the files here in Hugging Face format:

| Folder | Model | Files |
| --- | --- | --- |
| `models/clip/` | [openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32) | `config.json`, `preprocessor_config.json`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `vocab.json`, `merges.txt`, and `pytorch_model.bin` or `model.safetensors` |
| `models/segformer/` | [nvidia/segformer-b2-finetuned-ade-512-512](https://huggingface.co/nvidia/segformer-b2-finetuned-ade-512-512) | `config.json`, `preprocessor_config.json`, and `pytorch_model.bin` or `model.safetensors` |

Other CLIP sizes, and other SegFormer checkpoints fine-tuned on ADE20K, also load.
To keep the models elsewhere, set `PROPERTYVISION_MODELS_DIR` to the folder that
contains `clip/` and `segformer/`.
