"""Compiled LangGraph StateGraph for the centralized multi-agent research workflow."""

from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore

from app.agents.edges import route_from_orchestrator
from app.agents.nodes import (
    analyst_node,
    judge_node,
    memory_reader_node,
    memory_writer_node,
    orchestrator_node,
    planner_node,
    research_aggregator_node,
    research_worker_node,
    summarizer_node,
    validate_plan_node,
)
from app.agents.state import ResearchGraphState


def build_research_graph(
    *,
    checkpointer: BaseCheckpointSaver | None = None,
    store: BaseStore | None = None,
):
    """Build and compile the centralized LangGraph research workflow."""
    builder = StateGraph(ResearchGraphState)

    builder.add_node("memory_reader", memory_reader_node)
    builder.add_node("orchestrator", orchestrator_node)
    builder.add_node("planner", planner_node)
    builder.add_node("validate_plan", validate_plan_node)
    builder.add_node("research_worker", research_worker_node)
    builder.add_node("research_aggregator", research_aggregator_node)
    builder.add_node("analyst", analyst_node)
    builder.add_node("summarizer", summarizer_node)
    builder.add_node("judge", judge_node)
    builder.add_node("memory_writer", memory_writer_node)

    builder.add_edge(START, "memory_reader")
    builder.add_edge("memory_reader", "orchestrator")

    builder.add_conditional_edges(
        "orchestrator",
        route_from_orchestrator,
        [
            "planner",
            "research_worker",
            "analyst",
            "summarizer",
            "judge",
            "memory_writer",
            END,
        ],
    )

    builder.add_edge("planner", "validate_plan")
    builder.add_edge("validate_plan", "orchestrator")
    builder.add_edge("research_worker", "research_aggregator")
    builder.add_edge("research_aggregator", "orchestrator")
    builder.add_edge("analyst", "orchestrator")
    builder.add_edge("summarizer", "orchestrator")
    builder.add_edge("judge", "orchestrator")
    builder.add_edge("memory_writer", END)

    return builder.compile(checkpointer=checkpointer, store=store)
