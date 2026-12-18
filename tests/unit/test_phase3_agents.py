"""Phase 3 unit tests: arxiv/wikipedia/web/rag tools and centralized LangGraph orchestration."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import wikipedia
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from app.agents.graph import build_research_graph
from app.agents.registry import AGENT_REGISTRY, run_research_workflow
from app.core.config import Settings
from app.core.exceptions import ExternalToolError
from app.schemas.agent import AnalysisReport, EvaluationResult, ResearchPlan, Subtask
from app.schemas.document import RetrievedChunk
from app.schemas.tool_schemas import Evidence
from app.tools.arxiv_tool import run_arxiv_search
from app.tools.rag_search import run_rag_search
from app.tools.tool_registry import get_all_langchain_tools, get_tool_by_name, get_tool_for_mode
from app.tools.web_search import run_web_search
from app.tools.wikipedia_tool import run_wikipedia_search


def test_arxiv_search_tool_formats_metadata() -> None:
    fake_paper = SimpleNamespace(
        title="Attention Is All You Need",
        summary="We propose a new simple network architecture, the Transformer.",
        entry_id="http://arxiv.org/abs/1706.03762v7",
        published=datetime(2017, 6, 12, tzinfo=timezone.utc),
        authors=[SimpleNamespace(name="Ashish Vaswani"), SimpleNamespace(name="Noam Shazeer")],
        primary_category="cs.CL",
        pdf_url="http://arxiv.org/pdf/1706.03762v7",
    )
    mock_client = MagicMock()
    mock_client.results.return_value = [fake_paper]

    with patch("app.tools.arxiv_tool.arxiv.Client", return_value=mock_client):
        results = run_arxiv_search("transformer architecture", max_results=1)

    assert len(results) == 1
    assert results[0].source_type == "arxiv"
    assert "Ashish Vaswani" in results[0].claim
    assert results[0].source_url == "http://arxiv.org/abs/1706.03762v7"
    assert results[0].metadata["primary_category"] == "cs.CL"


def test_wikipedia_search_handles_disambiguation_and_page_error() -> None:
    fake_page = SimpleNamespace(
        title="Transformer (deep learning architecture)",
        summary="A transformer is a deep learning architecture.",
        url="https://en.wikipedia.org/wiki/Transformer_(deep_learning_architecture)",
        pageid=12345,
    )

    def fake_page_lookup(title: str, auto_suggest: bool = False):
        if title == "Transformer":
            raise wikipedia.DisambiguationError("Transformer", ["Transformer (deep learning architecture)"])
        if title == "MissingPage":
            raise wikipedia.PageError("MissingPage")
        return fake_page

    with (
        patch("app.tools.wikipedia_tool.wikipedia.set_lang"),
        patch("app.tools.wikipedia_tool.wikipedia.search", return_value=["Transformer", "MissingPage"]),
        patch("app.tools.wikipedia_tool.wikipedia.page", side_effect=fake_page_lookup),
    ):
        results = run_wikipedia_search("Transformer", max_results=2)

    assert len(results) == 1
    assert results[0].source_type == "wikipedia"
    assert results[0].source_title == "Transformer (deep learning architecture)"
    assert results[0].metadata["pageid"] == 12345


def test_web_search_requires_key_and_normalizes_results() -> None:
    no_key_settings = Settings(_env_file=None, TAVILY_API_KEY=None)
    with patch("app.tools.web_search.get_settings", return_value=no_key_settings):
        with pytest.raises(ExternalToolError, match="TAVILY_API_KEY"):
            run_web_search("latest llm benchmarks")

    keyed_settings = Settings(_env_file=None, TAVILY_API_KEY="tvly-test")
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "results": [{"title": "Benchmarks", "url": "https://example.com", "content": "Score 95%", "score": 0.91}]
    }
    mock_resp.raise_for_status.return_value = None

    with (
        patch("app.tools.web_search.get_settings", return_value=keyed_settings),
        patch("app.tools.web_search.requests.post", return_value=mock_resp),
    ):
        results = run_web_search("latest llm benchmarks")

    assert len(results) == 1
    assert results[0].source_type == "web"
    assert results[0].confidence == pytest.approx(0.91)


def test_rag_search_and_tool_registry() -> None:
    fake_chunk = RetrievedChunk(
        chunk_id="c1",
        document_id="doc-1",
        chunk_index=0,
        page_number=3,
        source_title="paper.pdf",
        source_url="/data/docs/paper.pdf",
        text="BGE embeddings map sentences to 768-d vectors.",
        score=0.88,
    )
    with patch("app.tools.rag_search.DocumentService.retrieve", return_value=[fake_chunk]):
        results = run_rag_search("BGE embeddings", top_k=2, document_id="doc-1")

    assert len(results) == 1
    assert results[0].source_type == "rag"
    assert results[0].metadata["page_number"] == 3

    tools = get_all_langchain_tools()
    assert len(tools) == 4
    assert get_tool_for_mode("arxiv").name == "arxiv_search"
    assert get_tool_by_name("wikipedia_search").name == "wikipedia_search"
    assert set(AGENT_REGISTRY.keys()) == {
        "orchestrator",
        "planner",
        "researcher",
        "analyst",
        "summarizer",
        "judge",
    }


def _mock_structured_llm(responses: list):
    llm = MagicMock()
    structured = MagicMock()
    structured.invoke.side_effect = responses
    llm.with_structured_output.return_value = structured
    return llm


def test_langgraph_parallel_workflow_and_memory_persistence() -> None:
    plan = ResearchPlan(
        query="Compare Transformer attention and state space models",
        subtasks=[
            Subtask(id="s1", task="Transformer attention paper", mode="arxiv"),
            Subtask(id="s2", task="Transformer overview", mode="wikipedia"),
            Subtask(id="s3", task="Recent SSM benchmarks", mode="web"),
        ],
    )
    analysis = AnalysisReport(
        key_insights=["Transformers use self-attention; SSMs scale linearly in sequence length."],
        needs_more_research=False,
    )
    eval_pass = EvaluationResult(
        passed=True,
        score=0.93,
        summary="Report accurately answers the query with citations.",
        confidence=0.95,
    )

    planner_llm = _mock_structured_llm([plan, plan])
    analyst_llm = _mock_structured_llm([analysis, analysis])
    judge_llm = _mock_structured_llm([eval_pass, eval_pass])

    summarizer_llm = MagicMock()
    summarizer_llm.invoke.return_value = AIMessage(
        content="## Executive Summary\nTransformers and SSMs trade off quadratic vs linear scaling."
    )

    researcher_llm = MagicMock()
    bound_researcher = MagicMock()
    # Force direct tool execution path cleanly via empty tool_calls
    bound_researcher.invoke.return_value = AIMessage(content="")
    researcher_llm.bind_tools.return_value = bound_researcher

    def fake_mode_search(mode, query, document_id=None, max_results=3):
        return [
            Evidence(
                claim=f"Evidence from {mode} for {query}",
                source_title=f"{mode.title()} Source",
                source_url=f"https://{mode}.example.org",
                confidence=0.85,
                source_type=mode,
            )
        ]

    checkpointer = InMemorySaver()
    store = InMemoryStore()

    with (
        patch("app.agents.nodes.get_planner_llm", return_value=planner_llm),
        patch("app.agents.nodes.get_researcher_llm", return_value=researcher_llm),
        patch("app.agents.nodes.get_analyst_llm", return_value=analyst_llm),
        patch("app.agents.nodes.get_summarizer_llm", return_value=summarizer_llm),
        patch("app.evaluation.evaluators.get_judge_llm", return_value=judge_llm),
        patch("app.agents.nodes.execute_mode_search", side_effect=fake_mode_search),
    ):
        state1 = run_research_workflow(
            "Compare Transformer attention and state space models",
            user_id="alice",
            thread_id="thread-1",
            checkpointer=checkpointer,
            store=store,
        )
        assert state1["status"] == "completed"
        assert len(state1["findings"]) == 3
        assert {f.source_type for f in state1["findings"]} == {"arxiv", "wikipedia", "web"}
        assert len(state1["citations"]) == 3
        assert state1["evaluation"].passed is True

        # Checkpointer persisted state for thread-1
        graph = build_research_graph(checkpointer=checkpointer, store=store)
        snapshot = graph.get_state({"configurable": {"thread_id": "thread-1"}})
        assert snapshot.values["status"] == "completed"

        # Second run for same user loads long-term memory from store
        state2 = run_research_workflow(
            "Follow-up on state space models",
            user_id="alice",
            thread_id="thread-2",
            checkpointer=checkpointer,
            store=store,
        )
        assert len(state2["user_memory"]) == 1
        assert "Transformer" in state2["user_memory"][0]


def test_langgraph_conditional_retries_validation_followup_and_revision() -> None:
    invalid_plan = ResearchPlan(query="RAG test", subtasks=[])
    valid_plan = ResearchPlan(
        query="RAG test",
        subtasks=[Subtask(id="s1", task="Check uploaded doc", mode="rag")],
    )
    analysis_need_more = AnalysisReport(
        key_insights=["Initial finding"],
        needs_more_research=True,
        follow_up_query="Check chunking parameters in uploaded doc",
    )
    analysis_done = AnalysisReport(
        key_insights=["Initial finding", "Chunk size is 800"],
        needs_more_research=False,
    )
    eval_fail = EvaluationResult(
        passed=False,
        score=0.45,
        summary="Missing details on chunk overlap.",
        issues=["Did not mention overlap."],
        confidence=0.8,
    )
    eval_pass = EvaluationResult(
        passed=True,
        score=0.91,
        summary="Revision addresses all issues.",
        confidence=0.92,
    )

    planner_llm = _mock_structured_llm([invalid_plan, valid_plan])
    analyst_llm = _mock_structured_llm([analysis_need_more, analysis_done])
    judge_llm = _mock_structured_llm([eval_fail, eval_pass])

    summarizer_llm = MagicMock()
    summarizer_llm.invoke.side_effect = [
        AIMessage(content="Draft 1"),
        AIMessage(content="Draft 2 with chunk overlap details"),
    ]

    researcher_llm = MagicMock()
    bound_researcher = MagicMock()
    bound_researcher.invoke.return_value = AIMessage(content="")
    researcher_llm.bind_tools.return_value = bound_researcher

    def fake_mode_search(mode, query, document_id=None, max_results=3):
        return [
            Evidence(
                claim=f"RAG chunk for {query} (doc={document_id})",
                source_title="uploaded.pdf",
                source_url="/data/docs/uploaded.pdf",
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
        result = run_research_workflow(
            "RAG test",
            document_id="doc-42",
            checkpointer=InMemorySaver(),
            store=InMemoryStore(),
        )

    assert result["status"] == "completed"
    assert result["plan_attempts"] == 2
    assert result["research_rounds"] == 2
    assert result["revision_count"] == 1
    assert result["draft_answer"] == "Draft 2 with chunk overlap details"
    assert len(result["findings"]) == 2


def test_research_worker_executes_langchain_tool_calls() -> None:
    from app.agents.nodes import research_worker_node

    researcher_llm = MagicMock()
    bound_llm = MagicMock()
    bound_llm.invoke.return_value = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "arxiv_search",
                "args": {"query": "attention mechanism", "max_results": 1},
                "id": "call-1",
            }
        ],
    )
    researcher_llm.bind_tools.return_value = bound_llm

    fake_paper_dict = [
        {
            "claim": "Attention paper summary",
            "source_title": "Attention Is All You Need",
            "source_url": "http://arxiv.org/abs/1706.03762",
            "confidence": 0.85,
            "source_type": "arxiv",
            "metadata": {},
        }
    ]
    fake_tool = MagicMock()
    fake_tool.name = "arxiv_search"
    fake_tool.invoke.return_value = fake_paper_dict

    with (
        patch("app.agents.nodes.get_researcher_llm", return_value=researcher_llm),
        patch("app.agents.nodes.get_tool_for_mode", return_value=fake_tool),
        patch("app.agents.nodes.get_tool_by_name", return_value=fake_tool),
    ):
        out = research_worker_node(
            {
                "subtask": Subtask(id="s1", task="Find attention paper", mode="arxiv"),
                "document_id": None,
            }
        )

    assert len(out["findings"]) == 1
    assert out["findings"][0].subtask_id == "s1"
    assert out["findings"][0].source_type == "arxiv"
    assert "tool-call" in out["execution_trace"][0]

