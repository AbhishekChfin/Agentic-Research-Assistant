"""LangGraph state definitions for the centralized multi-agent research workflow."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from app.schemas.agent import (
    AnalysisReport,
    Citation,
    EvaluationResult,
    EvidenceItem,
    ResearchPlan,
    Subtask,
)


class ResearchGraphState(TypedDict, total=False):
    """Shared working memory across the Central Orchestrator and specialized agents."""

    # Inputs
    query: str
    user_id: str
    document_id: str | None

    # Long-term memory context loaded from LangGraph Store
    user_memory: list[str]

    # Planning
    plan: ResearchPlan | None
    plan_valid: bool
    validation_feedback: list[str]
    plan_attempts: int

    # Parallel research findings (accumulated across Send branches)
    findings: Annotated[list[EvidenceItem], operator.add]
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
