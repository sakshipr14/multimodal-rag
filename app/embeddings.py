from functools import lru_cache
from pathlib import Path

import numpy as np

from .config import settings


@lru_cache(maxsize=1)
def text_encoder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings.text_model)


@lru_cache(maxsize=1)
def clip_encoder():
    from transformers import CLIPModel, CLIPProcessor

    return CLIPModel.from_pretrained(settings.vision_model), CLIPProcessor.from_pretrained(
        settings.vision_model
    )


def _normalize(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12, None)


def embed_text(texts: list[str]) -> np.ndarray:
    vectors = text_encoder().encode(texts, convert_to_numpy=True, show_progress_bar=False)
    return _normalize(vectors.astype("float32"))


def embed_clip_text(text: str) -> np.ndarray:
    import torch

    model, processor = clip_encoder()
    values = processor(text=[text], return_tensors="pt", padding=True)
    with torch.inference_mode():
        vector = model.get_text_features(**values).cpu().numpy().astype("float32")
    return _normalize(vector)


def embed_images(paths: list[str]) -> np.ndarray:
    import torch
    from PIL import Image

    model, processor = clip_encoder()
    images = [Image.open(Path(path)).convert("RGB") for path in paths]
    try:
        values = processor(images=images, return_tensors="pt")
        with torch.inference_mode():
            vector = model.get_image_features(**values).cpu().numpy().astype("float32")
        return _normalize(vector)
    finally:
        for image in images:
            image.close()
