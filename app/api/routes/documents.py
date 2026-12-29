"""Document upload (PDF), pasted text ingestion, and document listing endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Query, UploadFile
from sqlalchemy.orm import Session

from app.api.dependencies import get_db_session, get_document_service
from app.repositories.document_repo import DocumentRepository
from app.schemas.document import IngestedDocumentResult
from app.schemas.request import TextIngestRequest
from app.schemas.response import DocumentResponse
from app.services.document_service import DocumentService

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/upload", response_model=IngestedDocumentResult, status_code=201)
async def upload_pdf(
    file: UploadFile = File(...),
    max_tokens: int | None = Query(default=None, ge=1),
    force_rag: bool = Query(default=False),
    service: DocumentService = Depends(get_document_service),
) -> IngestedDocumentResult:
    """Upload a PDF, validate token budget via PyMuPDF, and route to direct context or Qdrant RAG."""
    content = await file.read()
    return service.ingest_pdf_bytes(
        filename=file.filename or "uploaded.pdf",
        content=content,
        max_tokens=max_tokens,
        force_rag=force_rag,
    )


@router.post("/text", response_model=IngestedDocumentResult, status_code=201)
def ingest_pasted_text(
    payload: TextIngestRequest,
    service: DocumentService = Depends(get_document_service),
) -> IngestedDocumentResult:
    """Ingest pasted or written text for direct context or Qdrant RAG."""
    return service.ingest_text(
        title=payload.title,
        text=payload.text,
        max_tokens=payload.max_tokens,
        force_rag=payload.force_rag,
    )


@router.get("", response_model=list[DocumentResponse])
def list_documents(
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db_session),
) -> list[DocumentResponse]:
    """List recently ingested PDF and text documents."""
    records = DocumentRepository(db).list_recent(limit=limit)
    return [DocumentResponse.model_validate(rec) for rec in records]
