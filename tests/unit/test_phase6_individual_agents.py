"""Phase 6 unit tests: individual agent nodes and Central Orchestrator routing rules."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage
from langgraph.store.memory import InMemoryStore

from app.agents.nodes import (
    analyst_node,
    judge_node,
    memory_reader_node,
    memory_writer_node,
    orchestrator_node,
    planner_node,
    summarizer_node,
    validate_plan_node,
)
from app.core.exceptions import LLMInvocationError
from app.schemas.agent import AnalysisReport, EvaluationResult, EvidenceItem, ResearchPlan, Subtask


def test_orchestrator_node_transitions_and_caps() -> None:
    assert orchestrator_node({"plan_valid": False, "plan_attempts": 0})["next_step"] == "planner"
    assert orchestrator_node({"plan_valid": False, "plan_attempts": 3, "max_plan_attempts": 3})["status"] == "failed"

    plan = ResearchPlan(query="q", subtasks=[Subtask(id="s1", task="t", mode="web")])
    assert orchestrator_node({"plan_valid": True, "plan": plan, "research_rounds": 0})["next_step"] == "research"
    assert orchestrator_node({"plan_valid": True, "plan": plan, "research_rounds": 1, "analysis": None})["next_step"] == "analyst"

    need_more = AnalysisReport(key_insights=["k"], needs_more_research=True, follow_up_query="more")
    assert (
        orchestrator_node(
            {
                "plan_valid": True,
                "plan": plan,
                "research_rounds": 1,
                "max_research_rounds": 2,
                "analysis": need_more,
            }
        )["next_step"]
        == "follow_up_research"
    )
    assert (
        orchestrator_node(
            {
                "plan_valid": True,
                "plan": plan,
                "research_rounds": 2,
                "max_research_rounds": 2,
                "analysis": need_more,
                "draft_answer": "",
            }
        )["next_step"]
        == "summarizer"
    )

    fail_eval = EvaluationResult(passed=False, score=0.4, summary="weak", confidence=0.8)
    assert (
        orchestrator_node(
            {
                "plan_valid": True,
                "plan": plan,
                "research_rounds": 1,
                "analysis": AnalysisReport(key_insights=["k"]),
                "draft_answer": "draft",
                "evaluation": fail_eval,
                "revision_count": 0,
                "max_revisions": 2,
            }
        )["next_step"]
        == "summarizer"
    )
    assert (
        orchestrator_node(
            {
                "plan_valid": True,
                "plan": plan,
                "research_rounds": 1,
                "analysis": AnalysisReport(key_insights=["k"]),
                "draft_answer": "draft",
                "evaluation": fail_eval,
                "revision_count": 2,
                "max_revisions": 2,
            }
        )["next_step"]
        == "memory_writer"
    )


def test_validate_plan_node_rules() -> None:
    empty = ResearchPlan(query="q", subtasks=[])
    assert validate_plan_node({"plan": empty})["plan_valid"] is False

    too_many = ResearchPlan(
        query="q",
        subtasks=[Subtask(id=f"s{i}", task="t", mode="web") for i in range(5)],
    )
    assert "maximum budget" in validate_plan_node({"plan": too_many})["validation_feedback"][0]

    dup_ids = ResearchPlan(
        query="q",
        subtasks=[
            Subtask(id="s1", task="t1", mode="web"),
            Subtask(id="s1", task="t2", mode="arxiv"),
        ],
    )
    assert "unique" in validate_plan_node({"plan": dup_ids})["validation_feedback"][0]

    missing_rag = ResearchPlan(
        query="q",
        subtasks=[Subtask(id="s1", task="t1", mode="web")],
    )
    res_doc = validate_plan_node({"plan": missing_rag, "document_id": "doc-1"})
    assert res_doc["plan_valid"] is False
    assert "rag" in res_doc["validation_feedback"][0]

    # When direct_context is already loaded, 'rag' subtask is NOT required
    res_direct = validate_plan_node(
        {"plan": missing_rag, "document_id": "doc-1", "direct_context": "Full short PDF text"}
    )
    assert res_direct["plan_valid"] is True


def test_individual_planner_analyst_summarizer_judge_and_memory_nodes() -> None:
    plan = ResearchPlan(query="Test", subtasks=[Subtask(id="s1", task="Do work", mode="arxiv")])
    planner_llm = MagicMock()
    planner_llm.with_structured_output.return_value.invoke.return_value = plan
    with patch("app.agents.nodes.get_planner_llm", return_value=planner_llm):
        p_out = planner_node({"query": "Test", "plan_attempts": 0})
    assert p_out["plan"] == plan
    assert p_out["plan_attempts"] == 1

    findings = [
        EvidenceItem(
            subtask_id="s1",
            claim="Claim A",
            source_title="Paper A",
            source_url="https://arxiv.org/abs/1",
            confidence=0.9,
            source_type="arxiv",
        )
    ]
    analysis = AnalysisReport(key_insights=["Insight A"], needs_more_research=False)
    analyst_llm = MagicMock()
    analyst_llm.with_structured_output.return_value.invoke.return_value = analysis
    with patch("app.agents.nodes.get_analyst_llm", return_value=analyst_llm):
        a_out = analyst_node({"query": "Test", "plan": plan, "findings": findings})
    assert a_out["analysis"].key_insights == ["Insight A"]

    # Summarizer handles multi-block AIMessage content (common with Gemini)
    summarizer_llm = MagicMock()
    summarizer_llm.invoke.return_value = AIMessage(content=[{"type": "text", "text": "Report body"}])
    with patch("app.agents.nodes.get_summarizer_llm", return_value=summarizer_llm):
        s_out = summarizer_node(
            {
                "query": "Test",
                "plan": plan,
                "findings": findings,
                "analysis": analysis,
                "evaluation": EvaluationResult(passed=False, score=0.3, summary="redo", confidence=0.8),
                "revision_count": 0,
            }
        )
    assert s_out["draft_answer"] == "Report body"
    assert s_out["revision_count"] == 1
    assert s_out["evaluation"] is None
    assert len(s_out["citations"]) == 1

    eval_ok = EvaluationResult(passed=True, score=0.95, summary="Great", confidence=0.95)
    judge_llm = MagicMock()
    judge_llm.with_structured_output.return_value.invoke.return_value = eval_ok
    with patch("app.evaluation.evaluators.get_judge_llm", return_value=judge_llm):
        j_out = judge_node(
            {
                "query": "Test",
                "plan": plan,
                "findings": findings,
                "analysis": analysis,
                "draft_answer": "Report body",
            }
        )
    assert j_out["evaluation"].passed is True

    store = InMemoryStore()
    w_out = memory_writer_node(
        {
            "query": "Test",
            "user_id": "u1",
            "draft_answer": "Report body",
            "citations": s_out["citations"],
            "evaluation": eval_ok,
        },
        config={"configurable": {"thread_id": "t1"}},
        store=store,
    )
    assert w_out["status"] == "completed"
    r_out = memory_reader_node({"query": "Test", "user_id": "u1"}, store=store)
    assert len(r_out["user_memory"]) == 1


def test_judge_node_requires_plan() -> None:
    with pytest.raises(LLMInvocationError, match="ResearchPlan"):
        judge_node({"query": "Test", "plan": None})
