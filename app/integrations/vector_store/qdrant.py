"""Qdrant client setup, collection management, indexing, and semantic retrieval."""

from __future__ import annotations

from functools import lru_cache

from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models

from app.core.config import get_settings
from app.core.exceptions import VectorStoreError
from app.core.logging import get_logger
from app.schemas.document import DocumentChunk, RetrievedChunk

logger = get_logger(__name__)


@lru_cache
def get_qdrant_client() -> QdrantClient:
    """Return a cached Qdrant client configured from settings."""
    settings = get_settings()
    api_key = settings.QDRANT_API_KEY.get_secret_value() if settings.QDRANT_API_KEY else None

    if settings.QDRANT_URL:
        return QdrantClient(url=settings.QDRANT_URL, api_key=api_key)
    return QdrantClient(host=settings.QDRANT_HOST, port=settings.QDRANT_PORT, api_key=api_key)


def ensure_qdrant_collection(
    collection_name: str | None = None,
    vector_size: int | None = None,
) -> str:
    """Create the Qdrant collection if it does not already exist."""
    settings = get_settings()
    target_collection = collection_name or settings.QDRANT_COLLECTION_NAME
    target_dim = vector_size or settings.EMBEDDING_DIM

    try:
        client = get_qdrant_client()
        if not client.collection_exists(collection_name=target_collection):
            client.create_collection(
                collection_name=target_collection,
                vectors_config=qdrant_models.VectorParams(
                    size=target_dim,
                    distance=qdrant_models.Distance.COSINE,
                ),
            )
            logger.info("Created Qdrant collection '%s' (dim=%d)", target_collection, target_dim)
        return target_collection
    except Exception as exc:
        raise VectorStoreError(
            f"Failed to ensure Qdrant collection '{target_collection}': {exc}"
        ) from exc


def upsert_chunks(
    chunks: list[DocumentChunk],
    vectors: list[list[float]],
    collection_name: str | None = None,
) -> str:
    """Upsert document chunks and their embedding vectors into Qdrant."""
    if len(chunks) != len(vectors):
        raise VectorStoreError(
            f"Mismatch between chunks ({len(chunks)}) and vectors ({len(vectors)})."
        )
    if not chunks:
        return collection_name or get_settings().QDRANT_COLLECTION_NAME

    target_collection = ensure_qdrant_collection(
        collection_name=collection_name,
        vector_size=len(vectors[0]),
    )
    points = [
        qdrant_models.PointStruct(
            id=chunk.chunk_id,
            vector=vector,
            payload={
                "document_id": chunk.document_id,
                "chunk_index": chunk.chunk_index,
                "page_number": chunk.page_number,
                "source_title": chunk.source_title,
                "source_url": chunk.source_url,
                "text": chunk.text,
                "token_count": chunk.token_count,
                "metadata": chunk.metadata,
            },
        )
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]

    try:
        get_qdrant_client().upsert(collection_name=target_collection, points=points, wait=True)
        return target_collection
    except Exception as exc:
        raise VectorStoreError(f"Failed to upsert chunks to Qdrant: {exc}") from exc


def search_qdrant(
    query_vector: list[float],
    *,
    top_k: int = 5,
    document_id: str | None = None,
    collection_name: str | None = None,
) -> list[RetrievedChunk]:
    """Query Qdrant for the top-k most similar chunks."""
    settings = get_settings()
    target_collection = collection_name or settings.QDRANT_COLLECTION_NAME
    query_filter = None
    if document_id:
        query_filter = qdrant_models.Filter(
            must=[
                qdrant_models.FieldCondition(
                    key="document_id",
                    match=qdrant_models.MatchValue(value=document_id),
                )
            ]
        )

    try:
        response = get_qdrant_client().query_points(
            collection_name=target_collection,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )
    except Exception as exc:
        raise VectorStoreError(f"Qdrant search failed: {exc}") from exc

    results: list[RetrievedChunk] = []
    for point in response.points:
        payload = point.payload or {}
        results.append(
            RetrievedChunk(
                chunk_id=str(point.id),
                document_id=str(payload.get("document_id", "")),
                chunk_index=int(payload.get("chunk_index", 0)),
                page_number=payload.get("page_number"),
                source_title=str(payload.get("source_title", "")),
                source_url=str(payload.get("source_url", "")),
                text=str(payload.get("text", "")),
                score=float(point.score),
                metadata=dict(payload.get("metadata") or {}),
            )
        )
    return results


def delete_document_chunks(document_id: str, collection_name: str | None = None) -> None:
    """Delete all indexed points belonging to a document_id."""
    target_collection = collection_name or get_settings().QDRANT_COLLECTION_NAME
    try:
        get_qdrant_client().delete(
            collection_name=target_collection,
            points_selector=qdrant_models.FilterSelector(
                filter=qdrant_models.Filter(
                    must=[
                        qdrant_models.FieldCondition(
                            key="document_id",
                            match=qdrant_models.MatchValue(value=document_id),
                        )
                    ]
                )
            ),
            wait=True,
        )
    except Exception as exc:
        raise VectorStoreError(f"Failed to delete chunks for '{document_id}': {exc}") from exc


def check_qdrant_health() -> tuple[bool, str]:
    """Verify Qdrant connectivity by listing collections."""
    try:
        get_qdrant_client().get_collections()
        return True, "ok"
    except Exception as exc:
        logger.warning("Qdrant health check failed: %s", exc)
        return False, str(exc)


def clear_qdrant_cache() -> None:
    """Reset cached Qdrant client (useful for tests)."""
    get_qdrant_client.cache_clear()
