"""Phase 1 foundation unit tests: config, LLM factories, DB/Qdrant setup, and /health."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from sqlalchemy.exc import OperationalError

from app.core.config import Settings, get_settings
from app.core.exceptions import ConfigurationError, ResearchAssistantError
from app.integrations.llm import (
    get_analyst_llm,
    get_judge_llm,
    get_planner_llm,
    get_researcher_llm,
    get_summarizer_llm,
)
from app.integrations.vector_store.qdrant import ensure_qdrant_collection
from app.main import create_app


def test_settings_database_urls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POSTGRES_USER", "u1")
    monkeypatch.setenv("POSTGRES_PASSWORD", "p1")
    monkeypatch.setenv("POSTGRES_HOST", "dbhost")
    monkeypatch.setenv("POSTGRES_PORT", "5433")
    monkeypatch.setenv("POSTGRES_DB", "mydb")
    monkeypatch.delenv("DATABASE_URL", raising=False)

    settings = Settings(_env_file=None)
    assert settings.sqlalchemy_database_url == "postgresql+psycopg://u1:p1@dbhost:5433/mydb"
    assert settings.psycopg_database_url == "postgresql://u1:p1@dbhost:5433/mydb"


def test_llm_role_config_split() -> None:
    settings = Settings(_env_file=None)
    assert settings.get_llm_role_config("planner").provider == "groq"
    assert settings.get_llm_role_config("researcher").provider == "groq"
    assert settings.get_llm_role_config("analyst").provider == "groq"
    assert settings.get_llm_role_config("summarizer").provider == "google_genai"
    assert settings.get_llm_role_config("judge").provider == "google_genai"


def test_missing_api_keys_raise_configuration_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    no_env_settings = Settings(_env_file=None, GROQ_API_KEY=None, GOOGLE_API_KEY=None)
    with patch("app.integrations.llm.base.get_settings", return_value=no_env_settings):
        with pytest.raises(ConfigurationError, match="GROQ_API_KEY"):
            get_planner_llm()
        with pytest.raises(ConfigurationError, match="GOOGLE_API_KEY"):
            get_summarizer_llm()


def test_separate_llm_instances_per_role(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    get_settings.cache_clear()

    planner = get_planner_llm()
    researcher = get_researcher_llm()
    analyst = get_analyst_llm()
    summarizer = get_summarizer_llm()
    judge = get_judge_llm()

    assert isinstance(planner, ChatGroq)
    assert isinstance(researcher, ChatGroq)
    assert isinstance(analyst, ChatGroq)
    assert isinstance(summarizer, ChatGoogleGenerativeAI)
    assert isinstance(judge, ChatGoogleGenerativeAI)

    # Distinct instances per role, cached within the same role
    assert planner is not researcher
    assert researcher is not analyst
    assert summarizer is not judge
    assert get_planner_llm() is planner


def test_ensure_qdrant_collection_idempotent() -> None:
    mock_client = MagicMock()
    mock_client.collection_exists.side_effect = [False, True]

    with patch("app.integrations.vector_store.qdrant.get_qdrant_client", return_value=mock_client):
        name1 = ensure_qdrant_collection("docs_test", 768)
        name2 = ensure_qdrant_collection("docs_test", 768)

    assert name1 == "docs_test"
    assert name2 == "docs_test"
    mock_client.create_collection.assert_called_once()


def test_health_endpoint_ok_and_degraded() -> None:
    app = create_app()
    client = TestClient(app)

    with (
        patch("app.main.check_postgres_health", return_value=(True, "ok")),
        patch("app.main.check_qdrant_health", return_value=(True, "ok")),
    ):
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"

    with (
        patch("app.main.check_postgres_health", return_value=(False, "connection refused")),
        patch("app.main.check_qdrant_health", return_value=(True, "ok")),
    ):
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "degraded"
    assert resp.json()["services"]["postgres"]["ok"] is False


def test_custom_exception_handler() -> None:
    app = create_app()

    @app.get("/boom")
    async def boom():
        raise ResearchAssistantError("something failed", details={"phase": 1})

    client = TestClient(app)
    resp = client.get("/boom")
    assert resp.status_code == 500
    assert resp.json() == {
        "error": "internal_error",
        "message": "something failed",
        "details": {"phase": 1},
    }


def test_sqlalchemy_exception_handler_returns_503() -> None:
    app = create_app()

    @app.get("/db-boom")
    async def db_boom():
        raise OperationalError("SELECT 1", {}, Exception("connection failed"))

    client = TestClient(app, raise_server_exceptions=False)
    resp = client.get("/db-boom")
    assert resp.status_code == 503
    assert resp.json()["error"] == "database_error"
