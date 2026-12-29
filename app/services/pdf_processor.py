"""PDF and text extraction, token-limit validation, and LangChain chunking."""

from __future__ import annotations

import hashlib
import re
import uuid
from pathlib import Path

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import get_settings
from app.core.exceptions import DocumentProcessingError
from app.schemas.document import DocumentChunk

_TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]")
_SAFE_FILENAME_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")


def estimate_token_count(text: str) -> int:
    """Estimate token count deterministically without external network calls."""
    if not text.strip():
        return 0
    return len(_TOKEN_PATTERN.findall(text))


def compute_sha256(data: bytes) -> str:
    """Return hex SHA-256 digest for deduplication."""
    return hashlib.sha256(data).hexdigest()


def sanitize_filename(filename: str) -> str:
    """Strip directory components and unsafe characters from an uploaded filename."""
    base = Path(filename).name.strip() or "document.pdf"
    cleaned = _SAFE_FILENAME_PATTERN.sub("_", base)
    return cleaned[:180]


def validate_pdf_bytes(filename: str, content: bytes, max_size_mb: int | None = None) -> None:
    """Validate uploaded PDF bytes before extraction."""
    settings = get_settings()
    limit_mb = max_size_mb if max_size_mb is not None else settings.MAX_PDF_FILE_SIZE_MB

    if not content:
        raise DocumentProcessingError("Uploaded PDF file is empty.")

    if len(content) > limit_mb * 1024 * 1024:
        raise DocumentProcessingError(
            f"PDF '{filename}' exceeds maximum allowed size of {limit_mb} MB.",
            details={"size_bytes": len(content), "max_size_mb": limit_mb},
        )

    if not content.lstrip().startswith(b"%PDF-"):
        raise DocumentProcessingError(
            f"File '{filename}' is not a valid PDF document.",
            details={"filename": filename},
        )


def save_pdf_locally(
    filename: str,
    content: bytes,
    document_id: str,
    target_dir: Path | None = None,
) -> Path:
    """Persist original PDF bytes locally under the configured document directory."""
    settings = get_settings()
    directory = target_dir or settings.PDF_UPLOAD_DIR
    directory.mkdir(parents=True, exist_ok=True)

    safe_name = sanitize_filename(filename)
    if not safe_name.lower().endswith(".pdf"):
        safe_name = f"{safe_name}.pdf"

    dest = directory / f"{document_id}_{safe_name}"
    dest.write_bytes(content)
    return dest


def save_text_locally(
    title: str,
    text: str,
    document_id: str,
    target_dir: Path | None = None,
) -> Path:
    """Persist raw/pasted text locally for direct-context loading."""
    settings = get_settings()
    directory = target_dir or settings.PDF_UPLOAD_DIR
    directory.mkdir(parents=True, exist_ok=True)

    safe_name = sanitize_filename(title)
    if not safe_name.lower().endswith(".txt"):
        safe_name = f"{safe_name}.txt"

    dest = directory / f"{document_id}_{safe_name}"
    dest.write_text(text, encoding="utf-8")
    return dest


def format_pages_as_text(pages: list[tuple[int, str]]) -> str:
    """Format extracted (page_num, text) pairs into a single prompt-ready string."""
    if len(pages) == 1:
        return pages[0][1]
    return "\n\n".join(f"[Page {page_num}]\n{text}" for page_num, text in pages)


def extract_pages_from_pdf(content: bytes) -> tuple[int, list[tuple[int, str]]]:
    """Extract non-empty page texts from PDF bytes using PyMuPDF.

    Returns (total_page_count, [(1_based_page_number, page_text), ...]).
    """
    try:
        doc = pymupdf.open(stream=content, filetype="pdf")
    except Exception as exc:
        raise DocumentProcessingError(f"Failed to open PDF with PyMuPDF: {exc}") from exc

    try:
        total_pages = len(doc)
        pages: list[tuple[int, str]] = []
        for idx in range(total_pages):
            text = doc[idx].get_text("text").strip()
            if text:
                pages.append((idx + 1, text))
    finally:
        doc.close()

    if not pages:
        raise DocumentProcessingError(
            "PDF contains no extractable text (it may be empty or scanned without OCR)."
        )
    return total_pages, pages


def enforce_token_limit(pages: list[tuple[int, str]], max_tokens: int | None = None) -> int:
    """Count total tokens across extracted pages and reject if over max_tokens."""
    settings = get_settings()
    limit = max_tokens if max_tokens is not None else settings.MAX_DOCUMENT_TOKENS

    total_tokens = sum(estimate_token_count(text) for _, text in pages)
    if total_tokens == 0:
        raise DocumentProcessingError("Document contains no extractable text tokens.")

    if total_tokens > limit:
        raise DocumentProcessingError(
            f"Document text contains {total_tokens} tokens, exceeding the limit of {limit} tokens.",
            details={"token_count": total_tokens, "max_tokens": limit},
        )
    return total_tokens


def chunk_pages(
    *,
    document_id: str,
    source_title: str,
    source_url: str,
    pages: list[tuple[int, str]],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[DocumentChunk]:
    """Split extracted pages into overlapping DocumentChunk objects."""
    settings = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or settings.CHUNK_SIZE,
        chunk_overlap=chunk_overlap if chunk_overlap is not None else settings.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[DocumentChunk] = []
    chunk_index = 0
    for page_num, page_text in pages:
        for piece in splitter.split_text(page_text):
            cleaned = piece.strip()
            if not cleaned:
                continue
            chunk_uuid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}:{chunk_index}"))
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_uuid,
                    document_id=document_id,
                    chunk_index=chunk_index,
                    page_number=page_num,
                    source_title=source_title,
                    source_url=source_url,
                    text=cleaned,
                    token_count=estimate_token_count(cleaned),
                    metadata={
                        "document_id": document_id,
                        "page_number": page_num,
                        "chunk_index": chunk_index,
                    },
                )
            )
            chunk_index += 1

    if not chunks:
        raise DocumentProcessingError("Chunking produced zero non-empty text chunks.")
    return chunks
