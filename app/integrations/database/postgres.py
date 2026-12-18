"""PostgreSQL SQLAlchemy engine, session management, and health checks."""

from __future__ import annotations

from collections.abc import Generator
from functools import lru_cache

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


def create_tables() -> None:
    """Create database tables for all registered SQLAlchemy ORM models."""
    import app.models.database  # noqa: F401

    Base.metadata.create_all(bind=get_engine())


@lru_cache
def get_engine() -> Engine:
    """Create and cache the SQLAlchemy engine."""
    settings = get_settings()
    return create_engine(
        settings.sqlalchemy_database_url,
        echo=settings.DB_ECHO,
        pool_pre_ping=True,
    )


@lru_cache
def get_session_factory() -> sessionmaker[Session]:
    """Return a cached SQLAlchemy session factory."""
    return sessionmaker(
        bind=get_engine(),
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a database session."""
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()


def check_postgres_health() -> tuple[bool, str]:
    """Verify PostgreSQL connectivity via a lightweight SELECT 1."""
    try:
        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        return True, "ok"
    except Exception as exc:
        logger.warning("PostgreSQL health check failed: %s", exc)
        return False, str(exc)


def clear_database_cache() -> None:
    """Reset cached engine and session factory (useful for tests)."""
    get_session_factory.cache_clear()
    get_engine.cache_clear()
