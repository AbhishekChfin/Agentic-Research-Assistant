"""Agent metadata registry and workflow execution helper."""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.store.base import BaseStore

from app.agents.graph import build_research_graph
from app.agents.state import ResearchGraphState
from app.core.config import AgentRole


@dataclass(frozen=True)
class AgentDescriptor:
    """Metadata describing a participating node/agent in the workflow."""

    name: str
    role: AgentRole | None
    responsibility: str


AGENT_REGISTRY: dict[str, AgentDescriptor] = {
    "orchestrator": AgentDescriptor(
        name="Central Orchestrator",
        role=None,
        responsibility="Controls execution order, parallel fan-out, retries, and termination.",
    ),
    "planner": AgentDescriptor(
        name="Planner Agent",
        role="planner",
        responsibility="Decomposes user query into 1-4 retrieval subtasks.",
    ),
    "researcher": AgentDescriptor(
        name="Researcher Agent",
        role="researcher",
        responsibility="Executes subtasks in parallel across web, rag, arxiv, and wikipedia tools.",
    ),
    "analyst": AgentDescriptor(
        name="Analyst Agent",
        role="analyst",
        responsibility="Synthesizes findings, checks reliability, and flags evidence gaps.",
    ),
    "summarizer": AgentDescriptor(
        name="Summarizer Agent",
        role="summarizer",
        responsibility="Produces the final citation-grounded research report.",
    ),
    "judge": AgentDescriptor(
        name="Judge / Evaluator Agent",
        role="judge",
        responsibility="Scores report accuracy and completeness and triggers revisions if needed.",
    ),
}


def run_research_workflow(
    query: str,
    *,
    user_id: str = "default",
    document_id: str | None = None,
    thread_id: str | None = None,
    max_plan_attempts: int = 3,
    max_research_rounds: int = 2,
    max_revisions: int = 2,
    checkpointer: BaseCheckpointSaver | None = None,
    store: BaseStore | None = None,
) -> ResearchGraphState:
    """Compile and execute the LangGraph research workflow for a query."""
    graph = build_research_graph(checkpointer=checkpointer, store=store)
    resolved_thread_id = thread_id or str(uuid.uuid4())
    initial_state: ResearchGraphState = {
        "query": query,
        "user_id": user_id,
        "document_id": document_id,
        "findings": [],
        "execution_trace": [],
        "plan_attempts": 0,
        "research_rounds": 0,
        "revision_count": 0,
        "max_plan_attempts": max_plan_attempts,
        "max_research_rounds": max_research_rounds,
        "max_revisions": max_revisions,
    }
    config = {"configurable": {"thread_id": resolved_thread_id}}
    return graph.invoke(initial_state, config=config)
