"""RAG retrieval tool querying ingested PDFs and text documents in Qdrant."""

from __future__ import annotations

from langchain_core.tools import tool

from app.schemas.tool_schemas import Evidence, RagSearchInput
from app.services.document_service import DocumentService


def run_rag_search(
    query: str,
    top_k: int = 5,
    document_id: str | None = None,
) -> list[Evidence]:
    """Query Qdrant for semantically matching document chunks."""
    chunks = DocumentService().retrieve(
        query=query,
        top_k=top_k,
        document_id=document_id,
        backend="qdrant",
    )
    return [
        Evidence(
            claim=chunk.text,
            source_title=chunk.source_title or f"Document {chunk.document_id}",
            source_url=chunk.source_url,
            confidence=max(0.0, min(1.0, float(chunk.score))),
            source_type="rag",
            metadata={
                "document_id": chunk.document_id,
                "chunk_id": chunk.chunk_id,
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
            },
        )
        for chunk in chunks
    ]


@tool("rag_search", args_schema=RagSearchInput)
def rag_search_tool(query: str, top_k: int = 5, document_id: str | None = None) -> list[dict]:
    """Search locally uploaded PDFs and pasted research documents indexed in Qdrant."""
    return [
        ev.model_dump()
        for ev in run_rag_search(query=query, top_k=top_k, document_id=document_id)
    ]
