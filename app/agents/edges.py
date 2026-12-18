"""Conditional routing and parallel Send fan-out edges for the research graph."""

from __future__ import annotations

from langgraph.graph import END
from langgraph.types import Send

from app.agents.state import ResearchGraphState
from app.schemas.agent import Subtask


def route_from_orchestrator(state: ResearchGraphState) -> str | list[Send]:
    """Route from Central Orchestrator to the next node or parallel research workers."""
    next_step = state.get("next_step", "end")
    document_id = state.get("document_id")

    if next_step == "research":
        plan = state.get("plan")
        if plan is None or not plan.subtasks:
            return END
        return [
            Send(
                "research_worker",
                {"subtask": subtask, "document_id": document_id},
            )
            for subtask in plan.subtasks
        ]

    if next_step == "follow_up_research":
        analysis = state.get("analysis")
        follow_up_query = (analysis.follow_up_query if analysis else None) or state["query"]
        mode = "rag" if document_id else "web"
        round_idx = state.get("research_rounds", 1) + 1
        subtask = Subtask(
            id=f"followup-{round_idx}",
            task=follow_up_query,
            mode=mode,
            success_criteria="Resolve evidence gap flagged by Analyst.",
        )
        return [Send("research_worker", {"subtask": subtask, "document_id": document_id})]

    if next_step in {"planner", "analyst", "summarizer", "judge", "memory_writer"}:
        return next_step

    return END
