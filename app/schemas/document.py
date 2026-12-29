"""Pydantic schemas for document ingestion, chunking, and semantic retrieval."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    """Single chunk extracted from a PDF or text source."""

    chunk_id: str
    document_id: str
    chunk_index: int
    page_number: int | None = None
    source_title: str
    source_url: str = ""
    text: str
    token_count: int
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestedDocumentResult(BaseModel):
    """Outcome of ingesting and indexing a document."""

    document_id: str
    filename: str
    source_type: Literal["pdf", "text"]
    page_count: int
    token_count: int
    chunk_count: int
    collection_name: str
    status: str
    retrieval_mode: Literal["direct_context", "rag"] = "rag"
    file_path: str | None = None
    deduplicated: bool = False


class RetrievedChunk(BaseModel):
    """Chunk returned by vector similarity search."""

    chunk_id: str
    document_id: str
    chunk_index: int
    page_number: int | None = None
    source_title: str
    source_url: str = ""
    text: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)
