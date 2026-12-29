"""FastAPI application factory."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.middleware import RequestContextMiddleware
from app.api.router import api_router
from app.core.config import get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import get_logger, setup_logging
from app.integrations.database.memory import ensure_langgraph_persistence_setup
from app.integrations.database.postgres import (
    check_postgres_health,
    create_tables,
)
from app.integrations.vector_store.qdrant import check_qdrant_health

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize logging and database tables on startup."""
    settings = get_settings()
    setup_logging(level=settings.LOG_LEVEL, json_format=settings.LOG_JSON)
    logger.info("Starting %s v%s (%s)", settings.APP_NAME, settings.APP_VERSION, settings.APP_ENV)
    if settings.APP_ENV != "test":
        try:
            create_tables()
            ensure_langgraph_persistence_setup()
            logger.info("Database and LangGraph persistence tables verified.")
        except Exception as exc:
            logger.warning("Could not initialize PostgreSQL tables at startup: %s", exc)
    yield
    logger.info("Shutting down %s", settings.APP_NAME)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()
    application = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.add_middleware(RequestContextMiddleware)
    register_exception_handlers(application)
    application.include_router(api_router)

    @application.get("/health", tags=["system"])
    async def health_check() -> dict:
        """Report application and backing service readiness."""
        pg_ok, pg_detail = check_postgres_health()
        qdrant_ok, qdrant_detail = check_qdrant_health()
        overall_ok = pg_ok and qdrant_ok
        return {
            "status": "ok" if overall_ok else "degraded",
            "version": settings.APP_VERSION,
            "services": {
                "postgres": {"ok": pg_ok, "detail": pg_detail},
                "qdrant": {"ok": qdrant_ok, "detail": qdrant_detail},
            },
        }

    return application


app = create_app()
