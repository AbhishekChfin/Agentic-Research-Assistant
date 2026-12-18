"""Shared pytest fixtures for unit and integration tests."""

from __future__ import annotations

import pytest

from app.core.config import get_settings
from app.integrations.database.postgres import clear_database_cache
from app.integrations.llm.base import clear_llm_cache
from app.integrations.vector_store.qdrant import clear_qdrant_cache


@pytest.fixture(autouse=True)
def reset_caches():
    """Clear settings and client caches before and after every test."""
    get_settings.cache_clear()
    clear_llm_cache()
    clear_database_cache()
    clear_qdrant_cache()
    yield
    get_settings.cache_clear()
    clear_llm_cache()
    clear_database_cache()
    clear_qdrant_cache()
