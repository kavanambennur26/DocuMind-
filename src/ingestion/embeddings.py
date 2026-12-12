
from functools import lru_cache
from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

from config.settings import EMBEDDING_MODEL


# Preserve compatibility with the existing FAISS index.
MODEL_NAME = EMBEDDING_MODEL
DEFAULT_BATCH_SIZE = 32
MAX_QUERY_LENGTH = 12000


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Load the embedding model once and reuse it."""
    model = SentenceTransformer(MODEL_NAME)

    if model is None:
        raise RuntimeError(
            f"Unable to load embedding model: {MODEL_NAME}"
        )

    return model


def _validate_texts(texts: Sequence[str]) -> list[str]:
    """Validate and normalize input document texts."""
    if isinstance(texts, (str, bytes)):
        raise TypeError(
            "Expected a sequence of text strings, not a single string."
        )

    try:
        normalized = [
            text.strip()
            for text in texts
            if isinstance(text, str) and text.strip()
        ]
    except TypeError as exc:
        raise TypeError(
            "Texts must be an iterable of strings."
        ) from exc

    if not normalized:
        raise ValueError(
            "Cannot generate embeddings for empty text."
        )

    return normalized


def _validate_vectors(
    vectors: np.ndarray,
    expected_count: int,
) -> np.ndarray:
    """Validate and normalize embedding vectors."""
    vectors = np.asarray(vectors, dtype=np.float32)

    if vectors.ndim != 2:
        raise ValueError(
            "Embedding output must be a two-dimensional matrix."
        )

    if vectors.shape[0] != expected_count:
        raise ValueError(
            "Embedding count does not match input text count."
        )

    if vectors.shape[1] <= 0:
        raise ValueError(
            "Embedding dimension must be positive."
        )

    if not np.isfinite(vectors).all():
        raise ValueError(
            "Embedding output contains NaN or infinite values."
        )

    norms = np.linalg.norm(vectors, axis=1)

    if np.any(norms <= 0):
        raise ValueError(
            "Embedding output contains zero-length vectors."
        )

    vectors = vectors / norms[:, np.newaxis]

    return np.ascontiguousarray(vectors, dtype=np.float32)


def embed_documents(
    texts: Sequence[str],
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> np.ndarray:
    """Generate normalized document embeddings in batches."""
    if (
        not isinstance(batch_size, int)
        or isinstance(batch_size, bool)
        or batch_size < 1
    ):
        raise ValueError(
            "batch_size must be a positive integer."
        )

    normalized_texts = _validate_texts(texts)
    model = get_embedding_model()

    vectors = model.encode(
        normalized_texts,
        batch_size=batch_size,
        show_progress_bar=len(normalized_texts) > batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    return _validate_vectors(
        vectors,
        expected_count=len(normalized_texts),
    )


@lru_cache(maxsize=512)
def _cached_query_embedding(
    query: str,
    model_name: str,
) -> tuple[float, ...]:
    """Cache repeated query embeddings."""
    if model_name != MODEL_NAME:
        raise RuntimeError(
            "Embedding model configuration changed."
        )

    model = get_embedding_model()

    vectors = model.encode(
        [query],
        batch_size=1,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    validated = _validate_vectors(
        vectors,
        expected_count=1,
    )

    return tuple(float(value) for value in validated[0])


def embed_query(query: str) -> np.ndarray:
    """Generate a normalized query embedding."""
    if not isinstance(query, str):
        raise TypeError("Query must be a string.")

    normalized_query = query.strip()

    if not normalized_query:
        raise ValueError("Query cannot be empty.")

    if len(normalized_query) > MAX_QUERY_LENGTH:
        raise ValueError(
            f"Query exceeds the {MAX_QUERY_LENGTH}-character limit."
        )

    cached = _cached_query_embedding(
        normalized_query,
        MODEL_NAME,
    )

    return np.ascontiguousarray(
        np.asarray(cached, dtype=np.float32).reshape(1, -1)
    )


def embedding_dimension() -> int:
    """Return the embedding model's vector dimension."""
    dimension = get_embedding_model().get_sentence_embedding_dimension()

    if not isinstance(dimension, int) or dimension <= 0:
        raise RuntimeError(
            "The embedding model returned an invalid dimension."
        )

    return dimension


def clear_query_embedding_cache() -> None:
    """Clear cached query embeddings."""
    _cached_query_embedding.cache_clear()


def get_embedding_cache_info():
    """Return query-cache statistics."""
    return _cached_query_embedding.cache_info()
