"""Generic SQLAlchemy CRUD repository."""

from __future__ import annotations

from typing import Generic, TypeVar

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.integrations.database.postgres import Base

ModelT = TypeVar("ModelT", bound=Base)


class BaseRepository(Generic[ModelT]):
    """Reusable base repository for standard CRUD operations."""

    def __init__(self, model: type[ModelT], session: Session) -> None:
        self.model = model
        self.session = session

    def add(self, instance: ModelT) -> ModelT:
        self.session.add(instance)
        self.session.commit()
        self.session.refresh(instance)
        return instance

    def get_by_id(self, record_id: str) -> ModelT | None:
        return self.session.get(self.model, record_id)

    def list_all(self, limit: int = 100, offset: int = 0) -> list[ModelT]:
        stmt = select(self.model).limit(limit).offset(offset)
        return list(self.session.scalars(stmt).all())

    def delete(self, instance: ModelT) -> None:
        self.session.delete(instance)
        self.session.commit()
