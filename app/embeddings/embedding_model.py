

from functools import lru_cache
from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384
DEFAULT_BATCH_SIZE = 16


class EmbeddingError(Exception):
    """Raised when embedding generation fails."""


@lru_cache(maxsize=1)
def load_embedding_model() -> SentenceTransformer:
    """
    Load and cache the local sentence-transformer model.

    The model is loaded once and reused across calls.
    CPU is selected to suit the project's hardware constraints.
    """

    try:
        return SentenceTransformer(
            MODEL_NAME,
            device="cpu",
        )
    except Exception as exc:
        raise EmbeddingError(
            f"Could not load embedding model '{MODEL_NAME}'."
        ) from exc


def embed_texts(
    texts: Sequence[str],
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> np.ndarray:
    """
    Generate normalized embeddings for a collection of texts.

    Returns:
        A float32 NumPy array with shape:
        (number_of_texts, EMBEDDING_DIMENSION)
    """

    if isinstance(texts, (str, bytes)):
        raise TypeError(
            "texts must be a sequence of strings, not a single string."
        )

    if not isinstance(texts, Sequence):
        raise TypeError("texts must be a sequence of strings.")

    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size <= 0
    ):
        raise ValueError("batch_size must be a positive integer.")

    if not texts:
        return np.empty(
            (0, EMBEDDING_DIMENSION),
            dtype=np.float32,
        )

    if not all(
        isinstance(text, str) and text.strip()
        for text in texts
    ):
        raise ValueError(
            "Every input text must be a non-empty string."
        )


    model = load_embedding_model()

    try:
        embeddings = model.encode(
            list(texts),
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
    except Exception as exc:
        raise EmbeddingError(
            "Failed to generate text embeddings."
        ) from exc

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    expected_shape = (
        len(texts),
        EMBEDDING_DIMENSION,
    )

    if embeddings.shape != expected_shape:
        raise EmbeddingError(
            f"Unexpected embedding shape: {embeddings.shape}. "
            f"Expected: {expected_shape}."
        )

    if not np.isfinite(embeddings).all():
        raise EmbeddingError(
            "Generated embeddings contain invalid numeric values."
        )

    return embeddings


def embed_text(text: str) -> np.ndarray:
    """Generate one normalized embedding vector."""

    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string.")

    return embed_texts([text])[0]


def get_embedding_dimension() -> int:
    """Return the configured embedding dimension."""

    return EMBEDDING_DIMENSION
