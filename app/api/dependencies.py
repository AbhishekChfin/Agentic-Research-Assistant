"""Shared FastAPI dependencies for DB sessions and services."""

from __future__ import annotations

from collections.abc import Generator

from fastapi import Depends
from sqlalchemy.orm import Session

from app.integrations.database.postgres import get_db
from app.services.agent_service import AgentService
from app.services.document_service import DocumentService


def get_db_session() -> Generator[Session, None, None]:
    """Yield a SQLAlchemy database session."""
    yield from get_db()


def get_agent_service() -> AgentService:
    """Provide an AgentService instance."""
    return AgentService()


def get_document_service(db: Session = Depends(get_db_session)) -> DocumentService:
    """Provide a DocumentService bound to the current request session."""
    return DocumentService(db=db)
