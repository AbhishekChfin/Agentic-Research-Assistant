"""Root API router aggregating v1 endpoint modules."""

from fastapi import APIRouter

from app.api.routes.documents import router as documents_router
from app.api.routes.reports import router as reports_router
from app.api.routes.research import router as research_router

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(research_router)
api_router.include_router(documents_router)
api_router.include_router(reports_router)
