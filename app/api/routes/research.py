"""Research workflow and agent metadata endpoints."""

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.agents.registry import AGENT_REGISTRY
from app.api.dependencies import get_agent_service, get_db_session
from app.schemas.request import ResearchRequest
from app.schemas.response import (
    AgentInfoResponse,
    ResearchTaskCreatedResponse,
    ResearchTaskDetailResponse,
    ResearchTaskSummaryResponse,
)
from app.services.agent_service import AgentService

router = APIRouter(tags=["research"])


@router.post("/research", response_model=ResearchTaskCreatedResponse, status_code=202)
def start_research(
    payload: ResearchRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db_session),
    service: AgentService = Depends(get_agent_service),
) -> ResearchTaskCreatedResponse:
    """Start a multi-agent research task for a topic query (with optional PDF or pasted text)."""
    return service.start_research(db, payload, background_tasks=background_tasks)


@router.get("/research", response_model=list[ResearchTaskSummaryResponse])
def list_research_history(
    user_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db_session),
    service: AgentService = Depends(get_agent_service),
) -> list[ResearchTaskSummaryResponse]:
    """List recent research tasks for history display."""
    return service.list_history(db, user_id=user_id, limit=limit)


@router.get("/research/{task_id}", response_model=ResearchTaskDetailResponse)
def get_research_task(
    task_id: str,
    db: Session = Depends(get_db_session),
    service: AgentService = Depends(get_agent_service),
) -> ResearchTaskDetailResponse:
    """Fetch status, incremental logs, findings, citations, and report for a task."""
    detail = service.get_task_detail(db, task_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Research task '{task_id}' not found.")
    return detail


@router.get("/agents", response_model=list[AgentInfoResponse])
def list_agents() -> list[AgentInfoResponse]:
    """Return metadata about the orchestrator and specialized agents."""
    return [
        AgentInfoResponse(
            key=key,
            name=desc.name,
            role=desc.role,
            responsibility=desc.responsibility,
        )
        for key, desc in AGENT_REGISTRY.items()
    ]
