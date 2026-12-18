"""Phase 6 integration tests: failures, retries, partial tool resilience, and memory isolation."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import requests
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from app.agents.graph import build_research_graph
from app.agents.registry import run_research_workflow
from app.core.config import Settings
from app.core.exceptions import ExternalToolError
from app.schemas.agent import AnalysisReport, EvaluationResult, ResearchPlan, Subtask
from app.schemas.tool_schemas import Evidence
from app.tools.web_search import run_web_search


def test_web_search_retries_transient_errors_and_recovers() -> None:
    keyed = Settings(_env_file=None, TAVILY_API_KEY="tvly-test")
    ok_resp = MagicMock()
    ok_resp.raise_for_status.return_value = None
    ok_resp.json.return_value = {
        "results": [{"title": "Recovered", "url": "https://ok.dev", "content": "ok", "score": 0.8}]
    }

    with (
        patch("app.tools.web_search.get_settings", return_value=keyed),
        patch(
            "app.tools.web_search.requests.post",
            side_effect=[requests.Timeout("timeout"), ok_resp],
        ) as post_mock,
    ):
        results = run_web_search("retry test")

    assert post_mock.call_count == 2
    assert len(results) == 1
    assert results[0].source_title == "Recovered"


def test_workflow_fails_cleanly_when_plan_validation_exhausts_budget() -> None:
    bad_plan = ResearchPlan(query="q", subtasks=[])
    planner_llm = MagicMock()
    planner_llm.with_structured_output.return_value.invoke.return_value = bad_plan

    with patch("app.agents.nodes.get_planner_llm", return_value=planner_llm):
        result = run_research_workflow(
            "q",
            max_plan_attempts=2,
            checkpointer=InMemorySaver(),
            store=InMemoryStore(),
        )

    assert result["status"] == "failed"
    assert result["plan_attempts"] == 2


def test_workflow_partial_tool_failure_and_revision_budget_caveats() -> None:
    plan = ResearchPlan(
        query="Multi-source resilience",
        subtasks=[
            Subtask(id="s1", task="Failing web task", mode="web"),
            Subtask(id="s2", task="Working arxiv task", mode="arxiv"),
        ],
    )
    analysis = AnalysisReport(key_insights=["Arxiv paper survived."], needs_more_research=False)
    always_fail_eval = EvaluationResult(
        passed=False,
        score=0.55,
        summary="Incomplete due to missing web source.",
        issues=["Web source failed."],
        confidence=0.8,
    )

    planner_llm = MagicMock()
    planner_llm.with_structured_output.return_value.invoke.return_value = plan
    analyst_llm = MagicMock()
    analyst_llm.with_structured_output.return_value.invoke.return_value = analysis
    judge_llm = MagicMock()
    judge_llm.with_structured_output.return_value.invoke.return_value = always_fail_eval

    summarizer_llm = MagicMock()
    summarizer_llm.invoke.return_value = AIMessage(content="Best-effort report from surviving sources.")
    researcher_llm = MagicMock()
    researcher_llm.bind_tools.return_value.invoke.return_value = AIMessage(content="")

    def flaky_search(mode, query, document_id=None, max_results=3):
        if mode == "web":
            raise ExternalToolError("Tavily down")
        return [
            Evidence(
                claim="Surviving arxiv finding",
                source_title="Surviving Paper",
                source_url="https://arxiv.org/abs/0001",
                confidence=0.85,
                source_type="arxiv",
            )
        ]

    with (
        patch("app.agents.nodes.get_planner_llm", return_value=planner_llm),
        patch("app.agents.nodes.get_researcher_llm", return_value=researcher_llm),
        patch("app.agents.nodes.get_analyst_llm", return_value=analyst_llm),
        patch("app.agents.nodes.get_summarizer_llm", return_value=summarizer_llm),
        patch("app.evaluation.evaluators.get_judge_llm", return_value=judge_llm),
        patch("app.agents.nodes.execute_mode_search", side_effect=flaky_search),
    ):
        result = run_research_workflow(
            "Multi-source resilience",
            max_revisions=1,
            checkpointer=InMemorySaver(),
            store=InMemoryStore(),
        )

    assert result["status"] == "completed_with_caveats"
    assert result["revision_count"] == 1
    assert len(result["findings"]) == 1
    assert result["findings"][0].source_title == "Surviving Paper"


def test_long_term_memory_isolated_per_user_and_checkpointed() -> None:
    plan = ResearchPlan(query="Topic", subtasks=[Subtask(id="s1", task="Lookup", mode="wikipedia")])
    analysis = AnalysisReport(key_insights=["Insight"], needs_more_research=False)
    eval_pass = EvaluationResult(passed=True, score=0.9, summary="Good", confidence=0.9)

    planner_llm = MagicMock()
    planner_llm.with_structured_output.return_value.invoke.return_value = plan
    analyst_llm = MagicMock()
    analyst_llm.with_structured_output.return_value.invoke.return_value = analysis
    judge_llm = MagicMock()
    judge_llm.with_structured_output.return_value.invoke.return_value = eval_pass
    summarizer_llm = MagicMock()
    summarizer_llm.invoke.return_value = AIMessage(content="Alice private research summary")
    researcher_llm = MagicMock()
    researcher_llm.bind_tools.return_value.invoke.return_value = AIMessage(content="")

    checkpointer = InMemorySaver()
    store = InMemoryStore()

    with (
        patch("app.agents.nodes.get_planner_llm", return_value=planner_llm),
        patch("app.agents.nodes.get_researcher_llm", return_value=researcher_llm),
        patch("app.agents.nodes.get_analyst_llm", return_value=analyst_llm),
        patch("app.agents.nodes.get_summarizer_llm", return_value=summarizer_llm),
        patch("app.evaluation.evaluators.get_judge_llm", return_value=judge_llm),
        patch(
            "app.agents.nodes.execute_mode_search",
            return_value=[
                Evidence(
                    claim="Wiki fact",
                    source_title="Wiki",
                    source_url="https://en.wikipedia.org/wiki/Test",
                    confidence=0.8,
                    source_type="wikipedia",
                )
            ],
        ),
    ):
        run_research_workflow(
            "Alice secret topic",
            user_id="alice",
            thread_id="t-alice",
            checkpointer=checkpointer,
            store=store,
        )
        bob_run = run_research_workflow(
            "Bob query",
            user_id="bob",
            thread_id="t-bob",
            checkpointer=checkpointer,
            store=store,
        )
        alice_followup = run_research_workflow(
            "Alice second query",
            user_id="alice",
            thread_id="t-alice-2",
            checkpointer=checkpointer,
            store=store,
        )

    assert bob_run["user_memory"] == []
    assert len(alice_followup["user_memory"]) == 1
    assert "Alice" in alice_followup["user_memory"][0]

    graph = build_research_graph(checkpointer=checkpointer, store=store)
    assert graph.get_state({"configurable": {"thread_id": "t-alice"}}).values["status"] == "completed"
