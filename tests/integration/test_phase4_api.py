"""Phase 4 integration tests: FastAPI endpoints, DB persistence, streaming logs, and reports."""

from __future__ import annotations

import math
from pathlib import Path
from unittest.mock import MagicMock, patch

import pymupdf
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from qdrant_client import QdrantClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.api.dependencies import get_agent_service, get_db_session
from app.core.config import Settings
from app.integrations.database.memory import open_in_memory_persistence
from app.integrations.database.postgres import Base
from app.main import create_app
from app.models import database as _db_models  # noqa: F401
from app.schemas.agent import AnalysisReport, EvaluationResult, ResearchPlan, Subtask
from app.schemas.tool_schemas import Evidence
from app.services.agent_service import AgentService


def _make_pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _deterministic_vector(text: str, dim: int = 8) -> list[float]:
    raw = [0.0] * dim
    for idx, ch in enumerate(text.lower()):
        raw[idx % dim] += (ord(ch) % 31) + 1.0
    norm = math.sqrt(sum(v * v for v in raw)) or 1.0
    return [v / norm for v in raw]


@pytest.fixture()
def api_client(tmp_path: Path):
    db_path = tmp_path / "test_app.db"
    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)

    memory_qdrant = QdrantClient(":memory:")
    test_settings = Settings(
        _env_file=None,
        APP_ENV="test",
        PDF_UPLOAD_DIR=tmp_path / "docs",
        EMBEDDING_DIM=8,
        QDRANT_COLLECTION_NAME="test_api_docs",
        DIRECT_CONTEXT_TOKEN_THRESHOLD=5,
        MAX_DOCUMENT_TOKENS=5000,
    )

    app = create_app()

    def override_db():
        session = session_factory()
        try:
            yield session
        finally:
            session.close()

    def override_agent_service():
        return AgentService(
            session_factory=session_factory,
            persistence_factory=open_in_memory_persistence,
        )

    app.dependency_overrides[get_db_session] = override_db
    app.dependency_overrides[get_agent_service] = override_agent_service

    with (
        patch("app.main.get_settings", return_value=test_settings),
        patch("app.services.pdf_processor.get_settings", return_value=test_settings),
        patch("app.services.document_service.get_settings", return_value=test_settings),
        patch("app.integrations.vector_store.qdrant.get_settings", return_value=test_settings),
        patch("app.integrations.vector_store.qdrant.get_qdrant_client", return_value=memory_qdrant),
        patch(
            "app.services.document_service.embed_texts",
            side_effect=lambda texts: [_deterministic_vector(t, 8) for t in texts],
        ),
        patch(
            "app.services.document_service.embed_query",
            side_effect=lambda q: _deterministic_vector(q, 8),
        ),
        TestClient(app) as client,
    ):
        yield client, session_factory

    app.dependency_overrides.clear()
    engine.dispose()


def test_list_agents_and_request_id_header(api_client) -> None:
    client, _ = api_client
    resp = client.get("/api/v1/agents")
    assert resp.status_code == 200
    assert "X-Request-ID" in resp.headers
    keys = {item["key"] for item in resp.json()}
    assert keys == {"orchestrator", "planner", "researcher", "analyst", "summarizer", "judge"}


def test_upload_pdf_and_token_limit_error(api_client) -> None:
    client, _ = api_client
    short_pdf = _make_pdf_bytes("Short note.")
    direct_resp = client.post(
        "/api/v1/documents/upload",
        files={"file": ("short.pdf", short_pdf, "application/pdf")},
    )
    assert direct_resp.status_code == 201
    direct_data = direct_resp.json()
    assert direct_data["status"] == "direct"
    assert direct_data["retrieval_mode"] == "direct_context"
    assert direct_data["chunk_count"] == 0

    rag_pdf = _make_pdf_bytes("FastAPI integrates cleanly with PyMuPDF and Qdrant.")
    resp = client.post(
        "/api/v1/documents/upload",
        files={"file": ("notes.pdf", rag_pdf, "application/pdf")},
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["status"] == "indexed"
    assert data["retrieval_mode"] == "rag"
    assert data["source_type"] == "pdf"

    # Exceeding token limit returns 422 JSON error
    big_pdf = _make_pdf_bytes(" ".join(["token"] * 30))
    err_resp = client.post(
        "/api/v1/documents/upload?max_tokens=5",
        files={"file": ("too_big.pdf", big_pdf, "application/pdf")},
    )
    assert err_resp.status_code == 422
    assert err_resp.json()["error"] == "document_processing_error"

    list_resp = client.get("/api/v1/documents")
    assert list_resp.status_code == 200
    assert len(list_resp.json()) == 3


def test_research_workflow_with_pasted_text_history_and_saved_reports(api_client) -> None:
    client, _ = api_client

    plan = ResearchPlan(
        query="Summarize the pasted RAG notes",
        subtasks=[Subtask(id="s1", task="Retrieve pasted RAG notes", mode="rag")],
    )
    analysis = AnalysisReport(
        key_insights=["Qdrant and BGE embeddings power local semantic search."],
        needs_more_research=False,
    )
    eval_pass = EvaluationResult(
        passed=True,
        score=0.94,
        summary="Accurate and grounded in the pasted text.",
        confidence=0.95,
    )

    planner_llm = MagicMock()
    planner_llm.with_structured_output.return_value.invoke.return_value = plan
    analyst_llm = MagicMock()
    analyst_llm.with_structured_output.return_value.invoke.return_value = analysis
    judge_llm = MagicMock()
    judge_llm.with_structured_output.return_value.invoke.return_value = eval_pass

    summarizer_llm = MagicMock()
    summarizer_llm.invoke.return_value = AIMessage(
        content="## Summary\nThe pasted notes describe local RAG with Qdrant and BGE."
    )

    researcher_llm = MagicMock()
    researcher_llm.bind_tools.return_value.invoke.return_value = AIMessage(content="")

    def fake_mode_search(mode, query, document_id=None, max_results=3):
        return [
            Evidence(
                claim=f"Grounded claim from {mode} (doc={document_id})",
                source_title="Pasted Research Context",
                source_url="",
                confidence=0.9,
                source_type=mode,
            )
        ]

    with (
        patch("app.agents.nodes.get_planner_llm", return_value=planner_llm),
        patch("app.agents.nodes.get_researcher_llm", return_value=researcher_llm),
        patch("app.agents.nodes.get_analyst_llm", return_value=analyst_llm),
        patch("app.agents.nodes.get_summarizer_llm", return_value=summarizer_llm),
        patch("app.evaluation.evaluators.get_judge_llm", return_value=judge_llm),
        patch("app.agents.nodes.execute_mode_search", side_effect=fake_mode_search),
    ):
        start_resp = client.post(
            "/api/v1/research",
            json={
                "query": "Summarize the pasted RAG notes",
                "user_id": "bob",
                "pasted_text": "Qdrant and BGE embeddings power local semantic retrieval.",
                "run_async": True,
            },
        )
        assert start_resp.status_code == 202
        created = start_resp.json()
        task_id = created["task_id"]
        assert created["document_id"] is not None

        # TestClient executes FastAPI BackgroundTasks before returning from .post()
        detail_resp = client.get(f"/api/v1/research/{task_id}")
        assert detail_resp.status_code == 200
        detail = detail_resp.json()
        assert detail["status"] == "completed"
        assert detail["evaluation_score"] == pytest.approx(0.94)
        assert "Qdrant" in detail["report_text"]
        assert len(detail["citations"]) == 1
        assert len(detail["logs"]) >= 5

    # History endpoint
    hist_resp = client.get("/api/v1/research?user_id=bob")
    assert hist_resp.status_code == 200
    assert len(hist_resp.json()) == 1

    # Save report CRUD
    save_resp = client.post(
        "/api/v1/reports",
        json={"task_id": task_id, "user_id": "bob", "title": "RAG Notes Report"},
    )
    assert save_resp.status_code == 201
    report_id = save_resp.json()["id"]

    list_reports = client.get("/api/v1/reports?user_id=bob")
    assert list_reports.status_code == 200
    assert len(list_reports.json()) == 1

    get_report = client.get(f"/api/v1/reports/{report_id}")
    assert get_report.status_code == 200
    assert get_report.json()["title"] == "RAG Notes Report"

    del_report = client.delete(f"/api/v1/reports/{report_id}")
    assert del_report.status_code == 204
    assert client.get(f"/api/v1/reports/{report_id}").status_code == 404


def test_research_failure_persists_failed_status(api_client) -> None:
    client, _ = api_client
    with patch("app.agents.nodes.get_planner_llm", side_effect=RuntimeError("Groq unavailable")):
        start_resp = client.post(
            "/api/v1/research",
            json={"query": "Failure resilience test", "run_async": True},
        )
    assert start_resp.status_code == 202
    task_id = start_resp.json()["task_id"]

    detail_resp = client.get(f"/api/v1/research/{task_id}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["status"] == "failed"
    assert "Groq unavailable" in (detail["error_message"] or "")
    assert detail["logs"][-1]["step_name"] == "failed"
