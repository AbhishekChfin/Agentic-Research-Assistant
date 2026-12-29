"""Application exception hierarchy and FastAPI error handlers."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from app.core.logging import get_logger

logger = get_logger(__name__)


class ResearchAssistantError(Exception):
    """Base exception for domain and infrastructure errors."""

    status_code: int = 500
    error_code: str = "internal_error"

    def __init__(self, message: str, *, details: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ConfigurationError(ResearchAssistantError):
    """Raised when required configuration or API credentials are missing/invalid."""

    status_code = 500
    error_code = "configuration_error"


class DatabaseError(ResearchAssistantError):
    """Raised on PostgreSQL connection or persistence errors."""

    status_code = 503
    error_code = "database_error"


class VectorStoreError(ResearchAssistantError):
    """Raised on Qdrant or vector index errors."""

    status_code = 503
    error_code = "vector_store_error"


class LLMInvocationError(ResearchAssistantError):
    """Raised when an LLM call fails after retries."""

    status_code = 502
    error_code = "llm_invocation_error"


class DocumentProcessingError(ResearchAssistantError):
    """Raised when PDF validation, extraction, or chunking fails."""

    status_code = 422
    error_code = "document_processing_error"


class ExternalToolError(ResearchAssistantError):
    """Raised when an external search/research tool fails."""

    status_code = 502
    error_code = "external_tool_error"


def register_exception_handlers(app: FastAPI) -> None:
    """Register global exception handlers on a FastAPI instance."""

    @app.exception_handler(ResearchAssistantError)
    async def handle_app_error(_: Request, exc: ResearchAssistantError) -> JSONResponse:
        logger.error("Application error [%s]: %s", exc.error_code, exc.message)
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": exc.error_code,
                "message": exc.message,
                "details": exc.details,
            },
        )

    @app.exception_handler(SQLAlchemyError)
    async def handle_db_error(_: Request, exc: SQLAlchemyError) -> JSONResponse:
        logger.error("Database error: %s", exc)
        return JSONResponse(
            status_code=503,
            content={
                "error": "database_error",
                "message": "Database connection or query failed. Ensure PostgreSQL is running and accessible.",
                "details": {"detail": str(exc)},
            },
        )
