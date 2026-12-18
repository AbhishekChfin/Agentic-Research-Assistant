"""Repository for DocumentRecord persistence."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.database import DocumentRecord
from app.repositories.base import BaseRepository


class DocumentRepository(BaseRepository[DocumentRecord]):
    """CRUD operations for uploaded/ingested research documents."""

    def __init__(self, session: Session) -> None:
        super().__init__(DocumentRecord, session)

    def get_by_sha256(self, sha256: str) -> DocumentRecord | None:
        stmt = select(DocumentRecord).where(DocumentRecord.sha256 == sha256)
        return self.session.scalar(stmt)

    def list_recent(self, limit: int = 50) -> list[DocumentRecord]:
        stmt = select(DocumentRecord).order_by(DocumentRecord.created_at.desc()).limit(limit)
        return list(self.session.scalars(stmt).all())

    def update_status(
        self,
        record: DocumentRecord,
        *,
        status: str,
        page_count: int | None = None,
        token_count: int | None = None,
        chunk_count: int | None = None,
        error_message: str | None = None,
    ) -> DocumentRecord:
        record.status = status
        if page_count is not None:
            record.page_count = page_count
        if token_count is not None:
            record.token_count = token_count
        if chunk_count is not None:
            record.chunk_count = chunk_count
        record.error_message = error_message
        self.session.add(record)
        self.session.commit()
        self.session.refresh(record)
        return record
