"""Document ingestion, threshold-based direct vs RAG routing, embedding, and retrieval."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Literal

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.exceptions import DocumentProcessingError
from app.core.logging import get_logger
from app.integrations.vector_store.embeddings import embed_query, embed_texts
from app.integrations.vector_store.faiss_store import FaissVectorStore
from app.integrations.vector_store.qdrant import search_qdrant, upsert_chunks
from app.models.database import DocumentRecord
from app.repositories.document_repo import DocumentRepository
from app.schemas.document import IngestedDocumentResult, RetrievedChunk
from app.services.pdf_processor import (
    chunk_pages,
    compute_sha256,
    enforce_token_limit,
    extract_pages_from_pdf,
    format_pages_as_text,
    sanitize_filename,
    save_pdf_locally,
    save_text_locally,
    validate_pdf_bytes,
)

logger = get_logger(__name__)


class DocumentService:
    """Coordinates PDF/text ingestion, direct-context threshold routing, and retrieval."""

    def __init__(
        self,
        db: Session | None = None,
        faiss_store: FaissVectorStore | None = None,
    ) -> None:
        self.db = db
        self.repo = DocumentRepository(db) if db is not None else None
        self.faiss_store = faiss_store

    def ingest_pdf_bytes(
        self,
        filename: str,
        content: bytes,
        *,
        max_tokens: int | None = None,
        collection_name: str | None = None,
        force_rag: bool = False,
    ) -> IngestedDocumentResult:
        """Validate, store locally, and either direct-register or RAG-index an uploaded PDF."""
        validate_pdf_bytes(filename, content)
        sha256 = compute_sha256(content)

        if existing := self._find_existing(sha256, collection_name):
            return existing

        doc_id = str(uuid.uuid4())
        saved_path = save_pdf_locally(filename, content, document_id=doc_id)
        total_pages, pages = extract_pages_from_pdf(content)

        return self._process_pages_and_persist(
            doc_id=doc_id,
            filename=sanitize_filename(filename),
            source_type="pdf",
            sha256=sha256,
            file_path=str(saved_path),
            page_count=total_pages,
            pages=pages,
            max_tokens=max_tokens,
            collection_name=collection_name,
            force_rag=force_rag,
        )

    def ingest_pdf_file(
        self,
        path: Path,
        *,
        max_tokens: int | None = None,
        collection_name: str | None = None,
        force_rag: bool = False,
    ) -> IngestedDocumentResult:
        """Ingest an existing PDF file from local disk."""
        if not path.exists() or not path.is_file():
            raise DocumentProcessingError(f"PDF file not found: {path}")
        return self.ingest_pdf_bytes(
            filename=path.name,
            content=path.read_bytes(),
            max_tokens=max_tokens,
            collection_name=collection_name,
            force_rag=force_rag,
        )

    def ingest_text(
        self,
        title: str,
        text: str,
        *,
        max_tokens: int | None = None,
        collection_name: str | None = None,
        force_rag: bool = False,
    ) -> IngestedDocumentResult:
        """Validate and either store for direct context or RAG-index pasted/written text."""
        cleaned = text.strip()
        if not cleaned:
            raise DocumentProcessingError("Pasted text content cannot be empty.")

        sha256 = compute_sha256(cleaned.encode("utf-8"))
        if existing := self._find_existing(sha256, collection_name):
            return existing

        doc_id = str(uuid.uuid4())
        safe_title = sanitize_filename(title) if title.strip() else f"text_{doc_id[:8]}"
        saved_path = save_text_locally(safe_title, cleaned, document_id=doc_id)

        return self._process_pages_and_persist(
            doc_id=doc_id,
            filename=safe_title,
            source_type="text",
            sha256=sha256,
            file_path=str(saved_path),
            page_count=1,
            pages=[(1, cleaned)],
            max_tokens=max_tokens,
            collection_name=collection_name,
            force_rag=force_rag,
        )

    def load_direct_context(self, document_id: str) -> tuple[str, str] | None:
        """Return (filename, full_text) if document_id uses direct-context mode, else None."""
        if self.repo is None:
            return None
        record = self.repo.get_by_id(document_id)
        if record is None or record.status != "direct" or not record.file_path:
            return None

        path = Path(record.file_path)
        if not path.exists():
            return None

        if record.source_type == "pdf":
            _, pages = extract_pages_from_pdf(path.read_bytes())
            return record.filename, format_pages_as_text(pages)
        return record.filename, path.read_text(encoding="utf-8")

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        document_id: str | None = None,
        backend: Literal["qdrant", "faiss"] = "qdrant",
        collection_name: str | None = None,
    ) -> list[RetrievedChunk]:
        """Embed a query and retrieve top-k matching chunks from Qdrant or FAISS."""
        query_vector = embed_query(query)
        if backend == "faiss":
            if self.faiss_store is None:
                raise DocumentProcessingError("FAISS backend requested but no FaissVectorStore is configured.")
            return self.faiss_store.search(query_vector, top_k=top_k, document_id=document_id)

        return search_qdrant(
            query_vector,
            top_k=top_k,
            document_id=document_id,
            collection_name=collection_name,
        )

    def _find_existing(
        self,
        sha256: str,
        collection_name: str | None,
    ) -> IngestedDocumentResult | None:
        if self.repo is None:
            return None
        existing = self.repo.get_by_sha256(sha256)
        if existing is None or existing.status not in {"indexed", "direct"}:
            return None

        target_collection = collection_name or get_settings().QDRANT_COLLECTION_NAME
        retrieval_mode: Literal["direct_context", "rag"] = (
            "direct_context" if existing.status == "direct" else "rag"
        )
        return IngestedDocumentResult(
            document_id=existing.id,
            filename=existing.filename,
            source_type=existing.source_type,  # type: ignore[arg-type]
            page_count=existing.page_count,
            token_count=existing.token_count,
            chunk_count=existing.chunk_count,
            collection_name=target_collection,
            status=existing.status,
            retrieval_mode=retrieval_mode,
            file_path=existing.file_path,
            deduplicated=True,
        )

    def _process_pages_and_persist(
        self,
        *,
        doc_id: str,
        filename: str,
        source_type: Literal["pdf", "text"],
        sha256: str,
        file_path: str | None,
        page_count: int,
        pages: list[tuple[int, str]],
        max_tokens: int | None,
        collection_name: str | None,
        force_rag: bool,
    ) -> IngestedDocumentResult:
        settings = get_settings()
        record: DocumentRecord | None = None
        if self.repo is not None:
            record = self.repo.add(
                DocumentRecord(
                    id=doc_id,
                    filename=filename,
                    source_type=source_type,
                    file_path=file_path,
                    sha256=sha256,
                    page_count=page_count,
                    status="processing",
                )
            )

        try:
            total_tokens = enforce_token_limit(pages, max_tokens=max_tokens)
            target_collection = collection_name or settings.QDRANT_COLLECTION_NAME

            # Short documents within DIRECT_CONTEXT_TOKEN_THRESHOLD skip Qdrant RAG indexing
            if not force_rag and total_tokens <= settings.DIRECT_CONTEXT_TOKEN_THRESHOLD:
                if self.repo is not None and record is not None:
                    self.repo.update_status(
                        record,
                        status="direct",
                        page_count=page_count,
                        token_count=total_tokens,
                        chunk_count=0,
                    )
                logger.info(
                    "Registered %s document '%s' for direct context (id=%s, pages=%d, tokens=%d <= %d)",
                    source_type,
                    filename,
                    doc_id,
                    page_count,
                    total_tokens,
                    settings.DIRECT_CONTEXT_TOKEN_THRESHOLD,
                )
                return IngestedDocumentResult(
                    document_id=doc_id,
                    filename=filename,
                    source_type=source_type,
                    page_count=page_count,
                    token_count=total_tokens,
                    chunk_count=0,
                    collection_name=target_collection,
                    status="direct",
                    retrieval_mode="direct_context",
                    file_path=file_path,
                    deduplicated=False,
                )

            chunks = chunk_pages(
                document_id=doc_id,
                source_title=filename,
                source_url=file_path or "",
                pages=pages,
            )
            vectors = embed_texts([c.text for c in chunks])
            target_collection = upsert_chunks(chunks, vectors, collection_name=collection_name)

            if self.faiss_store is not None:
                self.faiss_store.add_chunks(chunks, vectors)

            if self.repo is not None and record is not None:
                self.repo.update_status(
                    record,
                    status="indexed",
                    page_count=page_count,
                    token_count=total_tokens,
                    chunk_count=len(chunks),
                )

            logger.info(
                "Indexed %s document '%s' into Qdrant (id=%s, pages=%d, tokens=%d, chunks=%d)",
                source_type,
                filename,
                doc_id,
                page_count,
                total_tokens,
                len(chunks),
            )
            return IngestedDocumentResult(
                document_id=doc_id,
                filename=filename,
                source_type=source_type,
                page_count=page_count,
                token_count=total_tokens,
                chunk_count=len(chunks),
                collection_name=target_collection,
                status="indexed",
                retrieval_mode="rag",
                file_path=file_path,
                deduplicated=False,
            )
        except Exception as exc:
            if self.repo is not None and record is not None:
                self.repo.update_status(record, status="failed", error_message=str(exc))
            raise
