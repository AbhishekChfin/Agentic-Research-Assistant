"""Pydantic response schemas for FastAPI endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ResearchTaskCreatedResponse(BaseModel):
    """Response returned immediately when a research task is created."""

    task_id: str
    thread_id: str
    status: str
    document_id: str | None = None


class ExecutionLogEntryResponse(BaseModel):
    """Single agent step execution log entry."""

    model_config = ConfigDict(from_attributes=True)

    step_name: str
    status: str
    detail: str
    created_at: datetime


class ResearchTaskSummaryResponse(BaseModel):
    """Compact summary item for research history listing."""

    task_id: str
    user_id: str
    query: str
    status: str
    current_phase: str
    evaluation_score: float | None = None
    created_at: datetime
    completed_at: datetime | None = None


class ResearchTaskDetailResponse(BaseModel):
    """Full state, progress logs, findings, citations, and evaluation for a research task."""

    task_id: str
    thread_id: str
    user_id: str
    query: str
    document_id: str | None = None
    status: str
    current_phase: str
    plan: dict[str, Any] | None = None
    findings: list[dict[str, Any]] = Field(default_factory=list)
    analysis: dict[str, Any] | None = None
    report_text: str | None = None
    citations: list[dict[str, Any]] = Field(default_factory=list)
    evaluation: dict[str, Any] | None = None
    evaluation_score: float | None = None
    execution_trace: list[str] = Field(default_factory=list)
    logs: list[ExecutionLogEntryResponse] = Field(default_factory=list)
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime
    completed_at: datetime | None = None


class DocumentResponse(BaseModel):
    """Metadata response for an indexed PDF or text document."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    filename: str
    source_type: str
    page_count: int
    token_count: int
    chunk_count: int
    status: str
    error_message: str | None = None
    created_at: datetime


class SavedReportResponse(BaseModel):
    """Response model for a saved research report."""

    id: str
    task_id: str | None = None
    user_id: str
    title: str
    query: str
    report_markdown: str
    citations: list[dict[str, Any]] = Field(default_factory=list)
    evaluation_score: float | None = None
    created_at: datetime


class AgentInfoResponse(BaseModel):
    """Metadata describing an agent role in the workflow."""

    key: str
    name: str
    role: str | None = None
    responsibility: str
