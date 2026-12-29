"""End-to-end unit test of the full research pipeline across all layers."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pymupdf
from langchain_core.messages import AIMessage
from qdrant_client import QdrantClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.config import Settings
from app.evaluation.experiments import compute_report_grounding
from app.integrations.database.memory import open_in_memory_persistence
from app.integrations.database.postgres import Base
from app.models import database as _db_models  # noqa: F401
from app.schemas.agent import AnalysisReport, EvaluationResult, ResearchPlan, Subtask
from app.schemas.request import ResearchRequest
from app.services.agent_service import AgentService
from app.services.document_service import DocumentService


def _make_pdf_bytes(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _bow_vector(text: str, vocab: list[str]) -> list[float]:
    lowered = text.lower()
    vec = [float(lowered.count(term) + 0.1) for term in vocab]
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def test_full_pipeline_pdf_rag_tools_langgraph_and_persistence(tmp_path: Path) -> None:
    """Verify PDF -> PyMuPDF -> Qdrant -> LangGraph (rag+arxiv+wikipedia+web) -> DB -> Grounding."""
    vocab = ["langgraph", "qdrant", "pymupdf", "transformer", "attention", "tavily"]
    db_path = tmp_path / "pipeline.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)

    memory_qdrant = QdrantClient(":memory:")
    test_settings = Settings(
        _env_file=None,
        APP_ENV="test",
        TAVILY_API_KEY="tvly-test",
        PDF_UPLOAD_DIR=tmp_path / "docs",
        EMBEDDING_DIM=len(vocab),
        QDRANT_COLLECTION_NAME="pipeline_docs",
        DIRECT_CONTEXT_TOKEN_THRESHOLD=0,
        MAX_DOCUMENT_TOKENS=10_000,
    )

    pdf_bytes = _make_pdf_bytes(
        [
            "LangGraph coordinates stateful multi-agent research workflows with Qdrant and PyMuPDF.",
        ]
    )

    # Mock only external LLM & network boundaries; keep all internal tool/RAG/graph wiring real
    fake_arxiv_paper = SimpleNamespace(
        title="Attention Is All You Need",
        summary="Transformers rely on self-attention mechanisms for sequence modeling.",
        entry_id="https://arxiv.org/abs/1706.03762",
        published=datetime(2017, 6, 12, tzinfo=timezone.utc),
        authors=[SimpleNamespace(name="Ashish Vaswani")],
        primary_category="cs.CL",
        pdf_url="https://arxiv.org/pdf/1706.03762",
    )
    mock_arxiv_client = MagicMock()
    mock_arxiv_client.results.return_value = [fake_arxiv_paper]

    fake_wiki_page = SimpleNamespace(
        title="Transformer (deep learning architecture)",
        summary="A transformer is a deep learning architecture introduced in 2017.",
        url="https://en.wikipedia.org/wiki/Transformer_(deep_learning_architecture)",
        pageid=99,
    )

    mock_tavily_resp = MagicMock()
    mock_tavily_resp.raise_for_status.return_value = None
    mock_tavily_resp.json.return_value = {
        "results": [
            {
                "title": "Tavily Benchmark Post",
                "url": "https://tavily.com/blog/benchmarks",
                "content": "Tavily provides low-latency web search for agentic RAG.",
                "score": 0.9,
            }
        ]
    }

    with (
        patch("app.services.pdf_processor.get_settings", return_value=test_settings),
        patch("app.services.document_service.get_settings", return_value=test_settings),
        patch("app.integrations.vector_store.qdrant.get_settings", return_value=test_settings),
        patch("app.integrations.vector_store.qdrant.get_qdrant_client", return_value=memory_qdrant),
        patch("app.tools.web_search.get_settings", return_value=test_settings),
        patch("app.tools.web_search.requests.post", return_value=mock_tavily_resp),
        patch("app.tools.arxiv_tool.arxiv.Client", return_value=mock_arxiv_client),
        patch("app.tools.wikipedia_tool.wikipedia.set_lang"),
        patch("app.tools.wikipedia_tool.wikipedia.search", return_value=[fake_wiki_page.title]),
        patch("app.tools.wikipedia_tool.wikipedia.page", return_value=fake_wiki_page),
        patch(
            "app.services.document_service.embed_texts",
            side_effect=lambda texts: [_bow_vector(t, vocab) for t in texts],
        ),
        patch(
            "app.services.document_service.embed_query",
            side_effect=lambda q: _bow_vector(q, vocab),
        ),
    ):
        db = session_factory()
        doc_service = DocumentService(db=db)
        ingested = doc_service.ingest_pdf_bytes("architecture.pdf", pdf_bytes)
        assert ingested.status == "indexed"

        plan = ResearchPlan(
            query="Explain the architecture and transformer foundations",
            subtasks=[
                Subtask(id="s1", task="LangGraph Qdrant PyMuPDF architecture", mode="rag"),
                Subtask(id="s2", task="Attention Is All You Need", mode="arxiv"),
                Subtask(id="s3", task="Transformer deep learning", mode="wikipedia"),
                Subtask(id="s4", task="Tavily agentic RAG search", mode="web"),
            ],
        )
        analysis = AnalysisReport(
            key_insights=[
                "LangGraph, Qdrant, and PyMuPDF handle local orchestration and PDF RAG.",
                "Transformers use self-attention while Tavily supplies live web search.",
            ],
            needs_more_research=False,
        )
        eval_pass = EvaluationResult(
            passed=True,
            score=0.96,
            summary="Complete, grounded across all four retrieval sources.",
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
            content=(
                "## Research Report\n"
                "Per architecture.pdf, LangGraph coordinates agents with Qdrant and PyMuPDF. "
                "Attention Is All You Need and Transformer (deep learning architecture) explain "
                "self-attention, while Tavily Benchmark Post covers live web retrieval."
            )
        )

        # Researcher uses bind_tools -> invokes real LangChain tools for each subtask
        researcher_llm = MagicMock()
        researcher_llm.bind_tools.side_effect = lambda tools: SimpleNamespace(
            invoke=lambda _prompt, _tool=tools[0]: AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": _tool.name,
                        "args": {"query": "LangGraph Qdrant Transformer Tavily"},
                        "id": f"call-{_tool.name}",
                    }
                ],
            )
        )

        with (
            patch("app.agents.nodes.get_planner_llm", return_value=planner_llm),
            patch("app.agents.nodes.get_researcher_llm", return_value=researcher_llm),
            patch("app.agents.nodes.get_analyst_llm", return_value=analyst_llm),
            patch("app.agents.nodes.get_summarizer_llm", return_value=summarizer_llm),
            patch("app.evaluation.evaluators.get_judge_llm", return_value=judge_llm),
        ):
            agent_service = AgentService(
                session_factory=session_factory,
                persistence_factory=open_in_memory_persistence,
            )
            created = agent_service.start_research(
                db,
                ResearchRequest(
                    query="Explain the architecture and transformer foundations",
                    user_id="pipeline_user",
                    document_id=ingested.document_id,
                    run_async=False,
                ),
            )
            detail = agent_service.get_task_detail(db, created.task_id)

        db.close()

    engine.dispose()

    assert detail is not None
    assert detail.status == "completed"
    assert detail.evaluation_score == 0.96
    assert len(detail.findings) == 4
    assert {f["source_type"] for f in detail.findings} == {"rag", "arxiv", "wikipedia", "web"}
    assert len(detail.citations) == 4
    assert len(detail.logs) >= 6

    from app.schemas.agent import EvidenceItem

    grounding = compute_report_grounding(
        detail.report_text or "",
        [EvidenceItem(**item) for item in detail.findings],
    )
    assert grounding.grounding_ratio == 1.0


def test_pipeline_direct_context_skips_rag_for_small_pdf(tmp_path: Path) -> None:
    """Small PDFs <= DIRECT_CONTEXT_TOKEN_THRESHOLD skip Qdrant and pass full text directly."""
    db_path = tmp_path / "direct_pipeline.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)

    test_settings = Settings(
        _env_file=None,
        APP_ENV="test",
        PDF_UPLOAD_DIR=tmp_path / "docs",
        DIRECT_CONTEXT_TOKEN_THRESHOLD=4_000,
        MAX_DOCUMENT_TOKENS=10_000,
    )
    pdf_bytes = _make_pdf_bytes(["CoALA defines working, episodic, semantic, and procedural memory."])

    with (
        patch("app.services.pdf_processor.get_settings", return_value=test_settings),
        patch("app.services.document_service.get_settings", return_value=test_settings),
        patch("app.services.document_service.embed_texts") as embed_mock,
    ):
        db = session_factory()
        ingested = DocumentService(db=db).ingest_pdf_bytes("coala_short.pdf", pdf_bytes)
        assert ingested.status == "direct"
        assert ingested.chunk_count == 0
        embed_mock.assert_not_called()

        plan = ResearchPlan(
            query="Explain CoALA memories",
            subtasks=[Subtask(id="s1", task="Check CoALA paper on arXiv", mode="arxiv")],
        )
        analysis = AnalysisReport(
            key_insights=["CoALA defines 4 memory types directly from uploaded PDF and arXiv."],
            needs_more_research=False,
        )
        eval_pass = EvaluationResult(passed=True, score=0.95, summary="Grounded", confidence=0.95)

        planner_llm = MagicMock()
        planner_llm.with_structured_output.return_value.invoke.return_value = plan
        analyst_llm = MagicMock()
        analyst_llm.with_structured_output.return_value.invoke.return_value = analysis
        judge_llm = MagicMock()
        judge_llm.with_structured_output.return_value.invoke.return_value = eval_pass
        summarizer_llm = MagicMock()
        summarizer_llm.invoke.return_value = AIMessage(
            content="Per coala_short.pdf and CoALA Paper, agents use working, episodic, semantic, and procedural memory."
        )
        researcher_llm = MagicMock()
        researcher_llm.bind_tools.return_value.invoke.return_value = AIMessage(content="")

        fake_arxiv_paper = SimpleNamespace(
            title="CoALA Paper",
            summary="Cognitive Architectures for Language Agents.",
            entry_id="https://arxiv.org/abs/2309.02427",
            published=datetime(2023, 9, 5, tzinfo=timezone.utc),
            authors=[SimpleNamespace(name="Theodore Sumers")],
            primary_category="cs.AI",
            pdf_url="https://arxiv.org/pdf/2309.02427",
        )
        mock_arxiv_client = MagicMock()
        mock_arxiv_client.results.return_value = [fake_arxiv_paper]

        with (
            patch("app.agents.nodes.get_planner_llm", return_value=planner_llm),
            patch("app.agents.nodes.get_researcher_llm", return_value=researcher_llm),
            patch("app.agents.nodes.get_analyst_llm", return_value=analyst_llm),
            patch("app.agents.nodes.get_summarizer_llm", return_value=summarizer_llm),
            patch("app.evaluation.evaluators.get_judge_llm", return_value=judge_llm),
            patch("app.tools.arxiv_tool.arxiv.Client", return_value=mock_arxiv_client),
        ):
            agent_service = AgentService(
                session_factory=session_factory,
                persistence_factory=open_in_memory_persistence,
            )
            created = agent_service.start_research(
                db,
                ResearchRequest(
                    query="Explain CoALA memories",
                    document_id=ingested.document_id,
                    run_async=False,
                ),
            )
            detail = agent_service.get_task_detail(db, created.task_id)

        db.close()

    engine.dispose()

    assert detail is not None
    assert detail.status == "completed"
    assert len(detail.findings) == 2
    assert any(f["subtask_id"] == "direct_context" and "CoALA" in f["claim"] for f in detail.findings)
    assert any(c["title"] == "coala_short.pdf" for c in detail.citations)
