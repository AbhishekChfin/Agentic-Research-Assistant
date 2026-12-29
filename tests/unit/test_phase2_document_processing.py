"""Phase 2 unit tests: PyMuPDF extraction, token checks, chunking, Qdrant, FAISS, and DocumentService."""

from __future__ import annotations

import math
from pathlib import Path
from unittest.mock import patch

import pymupdf
import pytest
from qdrant_client import QdrantClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.exceptions import DocumentProcessingError
from app.integrations.database.postgres import Base
from app.integrations.vector_store.faiss_store import FaissVectorStore
from app.models.database import DocumentRecord  # noqa: F401
from app.repositories.document_repo import DocumentRepository
from app.services.document_service import DocumentService
from app.services.pdf_processor import (
    chunk_pages,
    enforce_token_limit,
    extract_pages_from_pdf,
    validate_pdf_bytes,
)


def _make_pdf_bytes(page_texts: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _deterministic_vector(text: str, dim: int = 8) -> list[float]:
    raw = [0.0] * dim
    for idx, ch in enumerate(text.lower()):
        raw[idx % dim] += (ord(ch) % 31) + 1.0
    norm = math.sqrt(sum(v * v for v in raw)) or 1.0
    return [v / norm for v in raw]


@pytest.fixture()
def sqlite_session() -> Session:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    factory = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)
    session = factory()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def test_validate_and_extract_pdf_with_pymupdf() -> None:
    pdf_bytes = _make_pdf_bytes(
        [
            "Page one discusses multi-agent planning and tool orchestration.",
            "Page two covers Qdrant vector storage and PostgreSQL checkpointing.",
        ]
    )
    validate_pdf_bytes("research.pdf", pdf_bytes)
    total_pages, pages = extract_pages_from_pdf(pdf_bytes)

    assert total_pages == 2
    assert len(pages) == 2
    assert pages[0][0] == 1
    assert "multi-agent planning" in pages[0][1]
    assert pages[1][0] == 2


def test_invalid_or_empty_pdf_rejected() -> None:
    with pytest.raises(DocumentProcessingError, match="empty"):
        validate_pdf_bytes("empty.pdf", b"")

    with pytest.raises(DocumentProcessingError, match="not a valid PDF"):
        validate_pdf_bytes("bad.pdf", b"not a pdf at all")

    blank_pdf = _make_pdf_bytes([""])
    with pytest.raises(DocumentProcessingError, match="no extractable text"):
        extract_pages_from_pdf(blank_pdf)


def test_enforce_token_limit_rejects_excess_tokens() -> None:
    pages = [(1, " ".join(["token"] * 50))]
    assert enforce_token_limit(pages, max_tokens=100) == 50

    with pytest.raises(DocumentProcessingError, match="exceeding the limit") as exc_info:
        enforce_token_limit(pages, max_tokens=20)
    assert exc_info.value.details["token_count"] == 50
    assert exc_info.value.details["max_tokens"] == 20


def test_chunk_pages_produces_deterministic_metadata() -> None:
    long_text = " ".join(f"sentence{i} about retrieval augmented generation." for i in range(40))
    chunks = chunk_pages(
        document_id="doc-123",
        source_title="sample.pdf",
        source_url="/tmp/sample.pdf",
        pages=[(1, long_text)],
        chunk_size=200,
        chunk_overlap=40,
    )
    assert len(chunks) > 1
    assert chunks[0].document_id == "doc-123"
    assert chunks[0].page_number == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].token_count > 0


def test_document_service_end_to_end_qdrant_faiss_and_dedup(
    sqlite_session: Session,
    tmp_path: Path,
) -> None:
    pdf_bytes = _make_pdf_bytes(
        [
            "LangGraph orchestrates stateful multi-agent research workflows.",
            "Qdrant stores dense BGE embeddings with document metadata.",
        ]
    )
    memory_qdrant = QdrantClient(":memory:")
    faiss_store = FaissVectorStore(dimension=8)
    test_settings = Settings(
        _env_file=None,
        PDF_UPLOAD_DIR=tmp_path / "docs",
        EMBEDDING_DIM=8,
        QDRANT_COLLECTION_NAME="test_docs",
        DIRECT_CONTEXT_TOKEN_THRESHOLD=0,
        MAX_DOCUMENT_TOKENS=5000,
    )

    with (
        patch("app.services.pdf_processor.get_settings", return_value=test_settings),
        patch("app.services.document_service.get_settings", return_value=test_settings),
        patch("app.integrations.vector_store.qdrant.get_settings", return_value=test_settings),
        patch("app.integrations.vector_store.qdrant.get_qdrant_client", return_value=memory_qdrant),
        patch(
            "app.services.document_service.embed_texts",
            side_effect=lambda texts: [_deterministic_vector(t, 8) for t in texts],
        ),
        patch(
            "app.services.document_service.embed_query",
            side_effect=lambda q: _deterministic_vector(q, 8),
        ),
    ):
        service = DocumentService(db=sqlite_session, faiss_store=faiss_store)

        result = service.ingest_pdf_bytes("paper.pdf", pdf_bytes)
        assert result.status == "indexed"
        assert result.source_type == "pdf"
        assert result.page_count == 2
        assert result.chunk_count >= 2
        assert result.deduplicated is False
        assert result.file_path is not None and Path(result.file_path).exists()

        # Re-ingesting identical bytes deduplicates via DocumentRepository
        dup = service.ingest_pdf_bytes("paper.pdf", pdf_bytes)
        assert dup.deduplicated is True
        assert dup.document_id == result.document_id

        # Text ingestion
        text_res = service.ingest_text("Custom Notes", "ArXiv and Wikipedia provide research context.")
        assert text_res.source_type == "text"
        assert text_res.status == "indexed"

        # Retrieval from both Qdrant and FAISS
        qdrant_hits = service.retrieve("LangGraph workflows", top_k=2, backend="qdrant")
        faiss_hits = service.retrieve("LangGraph workflows", top_k=2, backend="faiss")
        assert len(qdrant_hits) == 2
        assert len(faiss_hits) == 2

        # Token limit failure updates DB record status to 'failed'
        big_pdf = _make_pdf_bytes([" ".join(["word"] * 100)])
        with pytest.raises(DocumentProcessingError, match="exceeding the limit"):
            service.ingest_pdf_bytes("too_big.pdf", big_pdf, max_tokens=10)

        repo = DocumentRepository(sqlite_session)
        records = repo.list_recent()
        statuses = {r.filename: r.status for r in records}
        assert statuses["paper.pdf"] == "indexed"
        assert statuses["Custom_Notes"] == "indexed"
        assert statuses["too_big.pdf"] == "failed"


def test_direct_context_threshold_skips_rag_and_loads_text(
    sqlite_session: Session,
    tmp_path: Path,
) -> None:
    pdf_bytes = _make_pdf_bytes(["Short paper about CoALA memory architecture."])
    memory_qdrant = QdrantClient(":memory:")
    test_settings = Settings(
        _env_file=None,
        PDF_UPLOAD_DIR=tmp_path / "docs",
        EMBEDDING_DIM=8,
        QDRANT_COLLECTION_NAME="test_direct_docs",
        DIRECT_CONTEXT_TOKEN_THRESHOLD=500,
        MAX_DOCUMENT_TOKENS=5000,
    )

    with (
        patch("app.services.pdf_processor.get_settings", return_value=test_settings),
        patch("app.services.document_service.get_settings", return_value=test_settings),
        patch("app.integrations.vector_store.qdrant.get_settings", return_value=test_settings),
        patch("app.integrations.vector_store.qdrant.get_qdrant_client", return_value=memory_qdrant),
        patch("app.services.document_service.embed_texts") as embed_mock,
    ):
        service = DocumentService(db=sqlite_session)

        # Within threshold -> skips embedding & Qdrant
        direct_pdf = service.ingest_pdf_bytes("coala.pdf", pdf_bytes)
        assert direct_pdf.status == "direct"
        assert direct_pdf.retrieval_mode == "direct_context"
        assert direct_pdf.chunk_count == 0
        embed_mock.assert_not_called()

        loaded_pdf = service.load_direct_context(direct_pdf.document_id)
        assert loaded_pdf is not None
        assert loaded_pdf[0] == "coala.pdf"
        assert "CoALA memory architecture" in loaded_pdf[1]

        direct_txt = service.ingest_text("Quick Notes", "Short pasted notes for research.")
        assert direct_txt.status == "direct"
        loaded_txt = service.load_direct_context(direct_txt.document_id)
        assert loaded_txt is not None
        assert "Short pasted notes" in loaded_txt[1]

        # force_rag=True overrides threshold and indexes into Qdrant
        embed_mock.side_effect = lambda texts: [_deterministic_vector(t, 8) for t in texts]
        forced_rag = service.ingest_text("Forced RAG", "Same short notes forced to RAG.", force_rag=True)
        assert forced_rag.status == "indexed"
        assert forced_rag.retrieval_mode == "rag"
        assert forced_rag.chunk_count >= 1
        assert service.load_direct_context(forced_rag.document_id) is None
