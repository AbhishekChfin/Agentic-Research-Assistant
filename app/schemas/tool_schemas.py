"""Pydantic schemas for research tools and normalized evidence."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

RetrievalMode = Literal["web", "rag", "arxiv", "wikipedia"]


class Evidence(BaseModel):
    """Normalized evidence record returned by any research tool."""

    claim: str
    source_title: str
    source_url: str = ""
    confidence: float = Field(ge=0.0, le=1.0, default=0.7)
    source_type: RetrievalMode | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class WebSearchInput(BaseModel):
    """Input schema for Tavily web search tool."""

    query: str = Field(min_length=1, description="Web search query string.")
    max_results: int = Field(default=3, ge=1, le=10, description="Maximum number of web results.")


class RagSearchInput(BaseModel):
    """Input schema for semantic retrieval from ingested documents in Qdrant."""

    query: str = Field(min_length=1, description="Semantic search query for uploaded PDFs/texts.")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of top matching chunks to return.")
    document_id: str | None = Field(
        default=None,
        description="Optional document ID filter to scope search to a single uploaded document.",
    )


class ArxivSearchInput(BaseModel):
    """Input schema for academic paper search on arXiv."""

    query: str = Field(min_length=1, description="Academic search query for arXiv papers.")
    max_results: int = Field(default=3, ge=1, le=10, description="Maximum number of papers to return.")


class WikipediaSearchInput(BaseModel):
    """Input schema for Wikipedia encyclopedia search."""

    query: str = Field(min_length=1, description="Topic or entity query for Wikipedia.")
    max_results: int = Field(default=3, ge=1, le=10, description="Maximum number of articles to return.")
