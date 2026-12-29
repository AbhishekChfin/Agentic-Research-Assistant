"""LangGraph working memory state, reducers, and initialization."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from app.core.config import get_settings
from app.schemas.agent import (
    AnalysisReport,
    Citation,
    EvaluationResult,
    EvidenceItem,
    ResearchPlan,
    Subtask,
)


def merge_findings(
    existing: list[EvidenceItem] | None,
    incoming: list[EvidenceItem] | None,
) -> list[EvidenceItem]:
    """Deduplicate and bound evidence items accumulated across parallel workers."""
    max_items = get_settings().MAX_WORKING_FINDINGS
    merged: list[EvidenceItem] = []
    seen: set[tuple[str, str]] = set()

    for item in [*(existing or []), *(incoming or [])]:
        key = (item.source_url, item.claim[:120])
        if key in seen:
            continue
        seen.add(key)
        merged.append(item)

    if len(merged) <= max_items:
        return merged
    return sorted(merged, key=lambda x: x.confidence, reverse=True)[:max_items]


def merge_scratchpad(
    existing: dict[str, Any] | None,
    incoming: dict[str, Any] | None,
) -> dict[str, Any]:
    """Merge key-value working-memory scratchpad entries without clobbering sibling keys."""
    merged = dict(existing or {})
    for key, value in (incoming or {}).items():
        if value is None:
            merged.pop(key, None)
        else:
            merged[key] = value
    return merged


class ResearchGraphState(TypedDict, total=False):
    """Shared working memory across the Central Orchestrator and specialized agents."""

    # Inputs
    query: str
    user_id: str
    document_id: str | None
    document_name: str | None
    direct_context: str

    # Long-term memory context loaded from LangGraph Store
    user_memory: list[str]

    # Ephemeral key-value working scratchpad (persisted in checkpoints, not long-term store)
    scratchpad: Annotated[dict[str, Any], merge_scratchpad]

    # Planning
    plan: ResearchPlan | None
    plan_valid: bool
    validation_feedback: list[str]
    plan_attempts: int

    # Parallel research findings (deduplicated & bounded across Send branches)
    findings: Annotated[list[EvidenceItem], merge_findings]
    research_rounds: int

    # Analysis, synthesis, evaluation
    analysis: AnalysisReport | None
    draft_answer: str
    citations: list[Citation]
    evaluation: EvaluationResult | None
    revision_count: int

    # Orchestration limits & control
    max_plan_attempts: int
    max_research_rounds: int
    max_revisions: int
    next_step: str
    status: str
    execution_trace: Annotated[list[str], operator.add]


class SubtaskWorkerInput(TypedDict):
    """Input payload dispatched in parallel to each research worker via Send."""

    subtask: Subtask
    document_id: str | None


def create_initial_state(
    query: str,
    *,
    user_id: str = "default",
    document_id: str | None = None,
    document_name: str | None = None,
    direct_context: str = "",
    initial_findings: list[EvidenceItem] | None = None,
    max_plan_attempts: int = 3,
    max_research_rounds: int = 2,
    max_revisions: int = 2,
) -> ResearchGraphState:
    """Create a cleanly initialized working-memory state for a new research run."""
    return {
        "query": query,
        "user_id": user_id or "default",
        "document_id": document_id,
        "document_name": document_name,
        "direct_context": direct_context,
        "user_memory": [],
        "scratchpad": {},
        "findings": list(initial_findings or []),
        "execution_trace": [],
        "plan_attempts": 0,
        "research_rounds": 0,
        "revision_count": 0,
        "max_plan_attempts": max_plan_attempts,
        "max_research_rounds": max_research_rounds,
        "max_revisions": max_revisions,
    }
