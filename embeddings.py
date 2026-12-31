"""Local sentence-transformers embeddings, L2-normalised for cosine similarity."""
from __future__ import annotations

from functools import lru_cache

import numpy as np


class Embedder:
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device="cpu")

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(texts, batch_size=32, normalize_embeddings=True,
                                    convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vectors, dtype="float32")


@lru_cache(maxsize=1)
def get_embedder(model_name: str) -> Embedder:
    """Load the model once per process."""
    return Embedder(model_name)
