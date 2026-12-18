"""Optional local FAISS vector store for offline experimentation and fallback."""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np

from app.core.exceptions import VectorStoreError
from app.schemas.document import DocumentChunk, RetrievedChunk


class FaissVectorStore:
    """Lightweight in-memory / disk-persisted FAISS inner-product index."""

    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.records: list[dict] = []

    def add_chunks(self, chunks: list[DocumentChunk], vectors: list[list[float]]) -> None:
        """Add embedded DocumentChunk items to the local FAISS index."""
        if len(chunks) != len(vectors):
            raise VectorStoreError("Chunks and vectors must have the same length.")
        if not chunks:
            return

        matrix = np.array(vectors, dtype=np.float32)
        if matrix.shape[1] != self.dimension:
            raise VectorStoreError(
                f"Expected embedding dim {self.dimension}, got {matrix.shape[1]}."
            )
        faiss.normalize_L2(matrix)
        self.index.add(matrix)

        for chunk in chunks:
            self.records.append(chunk.model_dump())

    def search(
        self,
        query_vector: list[float],
        *,
        top_k: int = 5,
        document_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """Search the FAISS index and return RetrievedChunk objects."""
        if not self.records:
            return []

        vec = np.array([query_vector], dtype=np.float32)
        faiss.normalize_L2(vec)
        fetch_k = min(len(self.records), top_k * 3 if document_id else top_k)
        scores, positions = self.index.search(vec, fetch_k)

        results: list[RetrievedChunk] = []
        for score, pos in zip(scores[0], positions[0], strict=True):
            if pos < 0 or pos >= len(self.records):
                continue
            rec = self.records[pos]
            if document_id and rec.get("document_id") != document_id:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=str(rec.get("chunk_id", pos)),
                    document_id=str(rec.get("document_id", "")),
                    chunk_index=int(rec.get("chunk_index", 0)),
                    page_number=rec.get("page_number"),
                    source_title=str(rec.get("source_title", "")),
                    source_url=str(rec.get("source_url", "")),
                    text=str(rec.get("text", "")),
                    score=float(score),
                    metadata=dict(rec.get("metadata") or {}),
                )
            )
            if len(results) >= top_k:
                break
        return results

    @classmethod
    def from_embeddings_jsonl(cls, path: Path) -> FaissVectorStore:
        """Load precomputed embeddings JSONL (compatible with data/processed/embeddings/)."""
        if not path.exists():
            raise VectorStoreError(f"Embeddings file not found: {path}")

        rows: list[dict] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))

        if not rows:
            raise VectorStoreError(f"No embeddings found in {path}")

        vectors = np.array([r["embedding"] for r in rows], dtype=np.float32)
        faiss.normalize_L2(vectors)
        store = cls(dimension=int(vectors.shape[1]))
        store.index.add(vectors)
        for idx, r in enumerate(rows):
            store.records.append(
                {
                    "chunk_id": str(r.get("chunk_id", idx)),
                    "document_id": str(r.get("document_id", path.stem)),
                    "chunk_index": int(r.get("chunk_index", idx)),
                    "page_number": r.get("page_number"),
                    "source_title": r.get("source_title", path.stem),
                    "source_url": r.get("source_url", str(path)),
                    "text": r.get("text", ""),
                    "metadata": r.get("metadata", {}),
                }
            )
        return store
