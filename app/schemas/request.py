"""Pydantic request schemas for FastAPI endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ResearchRequest(BaseModel):
    """Payload to start a multi-agent research run."""

    query: str = Field(min_length=2, description="Research topic or question.")
    user_id: str = Field(default="default", min_length=1, max_length=64)
    document_id: str | None = Field(
        default=None,
        description="Optional ID of a previously uploaded PDF or text document.",
    )
    pasted_text: str | None = Field(
        default=None,
        description="Optional pasted/written text to index and research alongside the query.",
    )
    pasted_text_title: str = Field(default="Pasted Research Context", max_length=180)
    run_async: bool = Field(
        default=True,
        description="Run workflow in background (True) or wait for completion (False).",
    )


class TextIngestRequest(BaseModel):
    """Payload to index pasted/written research text into the vector store."""

    title: str = Field(default="Pasted Research Notes", min_length=1, max_length=180)
    text: str = Field(min_length=1)
    max_tokens: int | None = Field(default=None, ge=1)
    force_rag: bool = Field(default=False)


class SaveReportRequest(BaseModel):
    """Payload to bookmark/save a completed research report."""

    task_id: str = Field(min_length=1)
    title: str | None = Field(default=None, max_length=255)
    user_id: str = Field(default="default", min_length=1, max_length=64)
