"""Turn text into 384-number embeddings with all-MiniLM-L6-v2.

Uses fastembed, which runs the model with ONNX Runtime instead of PyTorch:
the same model and vector size, in a fraction of the memory, so the API fits
on a small server (Render's free plan has 512 MB).
"""

from __future__ import annotations

import numpy as np

from . import config

_model = None


def get_model():
    """Load the model once. The first call downloads it (~90 MB) into the cache."""
    global _model

    if _model is None:
        from fastembed import TextEmbedding

        # Check the model before keeping it: if the size is wrong, _model stays
        # None, so every later call fails the same way instead of quietly
        # returning vectors that don't fit the table.
        model = TextEmbedding(model_name=config.EMBEDDING_MODEL,
                              cache_dir=config.EMBEDDING_CACHE_DIR)
        dim = len(next(iter(model.embed(["dimension check"]))))
        if dim != config.EMBEDDING_DIM:
            raise RuntimeError(
                f"{config.EMBEDDING_MODEL} outputs {dim} dims but the table expects "
                f"{config.EMBEDDING_DIM}; change vector({config.EMBEDDING_DIM}) in db/init.sql"
            )
        _model = model
        
    return _model


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale each row to length 1, so cosine distance and dot product agree."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


def embed_texts(texts: list[str], batch_size: int = 64) -> np.ndarray:
    """One unit-length float32 vector per text, in the same order: shape (len(texts), 384)."""
    if not texts:
        return np.empty((0, config.EMBEDDING_DIM), dtype=np.float32)
    vectors = np.vstack(list(get_model().embed(texts, batch_size=batch_size)))
    return normalize(vectors.astype(np.float32))
