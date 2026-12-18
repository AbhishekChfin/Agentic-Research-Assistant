"""SentenceTransformer embedding generator for document chunks and queries."""

from __future__ import annotations

from functools import lru_cache

from app.core.config import get_settings
from app.core.exceptions import VectorStoreError
from app.core.logging import get_logger

logger = get_logger(__name__)


@lru_cache(maxsize=2)
def get_embedder(model_name: str | None = None):
    """Lazily load and cache the SentenceTransformer embedding model."""
    settings = get_settings()
    target_model = model_name or settings.EMBEDDING_MODEL
    try:
        from sentence_transformers import SentenceTransformer

        logger.info("Loading embedding model '%s'", target_model)
        return SentenceTransformer(target_model)
    except Exception as exc:
        raise VectorStoreError(f"Failed to load embedding model '{target_model}': {exc}") from exc


def embed_texts(texts: list[str], model_name: str | None = None) -> list[list[float]]:
    """Generate L2-normalized dense embeddings for a list of strings."""
    if not texts:
        return []
    model = get_embedder(model_name)
    vectors = model.encode(texts, normalize_embeddings=True)
    return [vec.tolist() for vec in vectors]


def embed_query(query: str, model_name: str | None = None) -> list[float]:
    """Generate a single L2-normalized embedding vector for a query string."""
    if not query.strip():
        raise VectorStoreError("Query text for embedding cannot be empty.")
    return embed_texts([query], model_name=model_name)[0]


def clear_embedder_cache() -> None:
    """Clear cached embedding model (useful in tests)."""
    get_embedder.cache_clear()
