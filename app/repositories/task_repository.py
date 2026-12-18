"""Repository for ResearchTaskRecord and AgentExecutionLogRecord CRUD."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.database import AgentExecutionLogRecord, ResearchTaskRecord
from app.repositories.base import BaseRepository


class ResearchTaskRepository(BaseRepository[ResearchTaskRecord]):
    """Persistence operations for research runs and per-step execution logs."""

    def __init__(self, session: Session) -> None:
        super().__init__(ResearchTaskRecord, session)

    def list_by_user(self, user_id: str | None = None, limit: int = 50) -> list[ResearchTaskRecord]:
        stmt = select(ResearchTaskRecord).order_by(ResearchTaskRecord.created_at.desc()).limit(limit)
        if user_id:
            stmt = (
                select(ResearchTaskRecord)
                .where(ResearchTaskRecord.user_id == user_id)
                .order_by(ResearchTaskRecord.created_at.desc())
                .limit(limit)
            )
        return list(self.session.scalars(stmt).all())

    def append_log(
        self,
        task_id: str,
        *,
        step_name: str,
        status: str = "completed",
        detail: str = "",
    ) -> AgentExecutionLogRecord:
        entry = AgentExecutionLogRecord(
            task_id=task_id,
            step_name=step_name,
            status=status,
            detail=detail,
        )
        self.session.add(entry)
        self.session.commit()
        self.session.refresh(entry)
        return entry

    def update_progress(
        self,
        task: ResearchTaskRecord,
        *,
        status: str,
        current_phase: str,
        plan_json: dict | None = None,
        findings_json: list | None = None,
        analysis_json: dict | None = None,
        report_text: str | None = None,
        citations_json: list | None = None,
        evaluation_json: dict | None = None,
        evaluation_score: float | None = None,
        execution_trace_json: list | None = None,
        error_message: str | None = None,
        mark_completed: bool = False,
    ) -> ResearchTaskRecord:
        task.status = status
        task.current_phase = current_phase
        if plan_json is not None:
            task.plan_json = plan_json
        if findings_json is not None:
            task.findings_json = findings_json
        if analysis_json is not None:
            task.analysis_json = analysis_json
        if report_text is not None:
            task.report_text = report_text
        if citations_json is not None:
            task.citations_json = citations_json
        if evaluation_json is not None:
            task.evaluation_json = evaluation_json
        if evaluation_score is not None:
            task.evaluation_score = evaluation_score
        if execution_trace_json is not None:
            task.execution_trace_json = execution_trace_json
        if error_message is not None:
            task.error_message = error_message
        if mark_completed:
            task.completed_at = datetime.now(timezone.utc)

        self.session.add(task)
        self.session.commit()
        self.session.refresh(task)
        return task
