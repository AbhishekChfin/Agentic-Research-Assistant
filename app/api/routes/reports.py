"""Saved research report CRUD endpoints."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.api.dependencies import get_db_session
from app.models.database import SavedReportRecord
from app.repositories.report_repository import SavedReportRepository
from app.repositories.task_repository import ResearchTaskRepository
from app.schemas.request import SaveReportRequest
from app.schemas.response import SavedReportResponse

router = APIRouter(prefix="/reports", tags=["reports"])


def _to_response(record: SavedReportRecord) -> SavedReportResponse:
    return SavedReportResponse(
        id=record.id,
        task_id=record.task_id,
        user_id=record.user_id,
        title=record.title,
        query=record.query,
        report_markdown=record.report_markdown,
        citations=record.citations_json or [],
        evaluation_score=record.evaluation_score,
        created_at=record.created_at,
    )


@router.post("", response_model=SavedReportResponse, status_code=201)
def save_report(
    payload: SaveReportRequest,
    db: Session = Depends(get_db_session),
) -> SavedReportResponse:
    """Bookmark/save the generated report from a completed research task."""
    task = ResearchTaskRepository(db).get_by_id(payload.task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"Research task '{payload.task_id}' not found.")
    if not task.report_text:
        raise HTTPException(status_code=400, detail="Research task does not have a generated report yet.")

    report = SavedReportRepository(db).add(
        SavedReportRecord(
            id=str(uuid.uuid4()),
            task_id=task.id,
            user_id=payload.user_id or task.user_id,
            title=(payload.title or task.query[:120]).strip(),
            query=task.query,
            report_markdown=task.report_text,
            citations_json=task.citations_json or [],
            evaluation_score=task.evaluation_score,
        )
    )
    return _to_response(report)


@router.get("", response_model=list[SavedReportResponse])
def list_saved_reports(
    user_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db_session),
) -> list[SavedReportResponse]:
    """List saved research reports."""
    records = SavedReportRepository(db).list_by_user(user_id=user_id, limit=limit)
    return [_to_response(rec) for rec in records]


@router.get("/{report_id}", response_model=SavedReportResponse)
def get_saved_report(
    report_id: str,
    db: Session = Depends(get_db_session),
) -> SavedReportResponse:
    """Retrieve a single saved research report."""
    record = SavedReportRepository(db).get_by_id(report_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Saved report '{report_id}' not found.")
    return _to_response(record)


@router.delete("/{report_id}", status_code=204)
def delete_saved_report(
    report_id: str,
    db: Session = Depends(get_db_session),
) -> None:
    """Delete a saved research report."""
    repo = SavedReportRepository(db)
    record = repo.get_by_id(report_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Saved report '{report_id}' not found.")
    repo.delete(record)
