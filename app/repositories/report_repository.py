"""Repository for SavedReportRecord CRUD."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.database import SavedReportRecord
from app.repositories.base import BaseRepository


class SavedReportRepository(BaseRepository[SavedReportRecord]):
    """CRUD operations for saved research reports."""

    def __init__(self, session: Session) -> None:
        super().__init__(SavedReportRecord, session)

    def list_by_user(self, user_id: str | None = None, limit: int = 50) -> list[SavedReportRecord]:
        stmt = select(SavedReportRecord).order_by(SavedReportRecord.created_at.desc()).limit(limit)
        if user_id:
            stmt = (
                select(SavedReportRecord)
                .where(SavedReportRecord.user_id == user_id)
                .order_by(SavedReportRecord.created_at.desc())
                .limit(limit)
            )
        return list(self.session.scalars(stmt).all())
