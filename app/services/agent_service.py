"""Service layer orchestrating research execution, streaming logs, and persistence."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any

from fastapi import BackgroundTasks
from pydantic import BaseModel
from sqlalchemy.orm import Session, sessionmaker

from app.agents.graph import build_research_graph
from app.agents.state import ResearchGraphState
from app.core.config import get_settings
from app.core.exceptions import ResearchAssistantError
from app.core.logging import get_logger
from app.integrations.database.memory import (
    open_in_memory_persistence,
    open_postgres_persistence,
)
from app.integrations.database.postgres import get_session_factory
from app.models.database import ResearchTaskRecord
from app.repositories.task_repository import ResearchTaskRepository
from app.schemas.request import ResearchRequest
from app.schemas.response import (
    ExecutionLogEntryResponse,
    ResearchTaskCreatedResponse,
    ResearchTaskDetailResponse,
    ResearchTaskSummaryResponse,
)
from app.services.document_service import DocumentService

logger = get_logger(__name__)


def _serialize_item(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump()
    if isinstance(value, list):
        return [_serialize_item(v) for v in value]
    if isinstance(value, dict):
        return {k: _serialize_item(v) for k, v in value.items()}
    return value


class AgentService:
    """Coordinates research task creation, LangGraph streaming, and DB tracking."""

    def __init__(
        self,
        session_factory: sessionmaker[Session] | None = None,
        persistence_factory: Callable[[], AbstractContextManager[tuple[Any, Any]]] | None = None,
    ) -> None:
        self.session_factory = session_factory or get_session_factory()
        self.persistence_factory = persistence_factory

    def start_research(
        self,
        db: Session,
        request: ResearchRequest,
        background_tasks: BackgroundTasks | None = None,
    ) -> ResearchTaskCreatedResponse:
        """Create a ResearchTaskRecord, ingest any pasted text, and run/schedule execution."""
        document_id = request.document_id
        if request.pasted_text and request.pasted_text.strip() and not document_id:
            ingested = DocumentService(db=db).ingest_text(
                title=request.pasted_text_title,
                text=request.pasted_text,
            )
            document_id = ingested.document_id

        task_id = str(uuid.uuid4())
        thread_id = str(uuid.uuid4())
        repo = ResearchTaskRepository(db)
        task = repo.add(
            ResearchTaskRecord(
                id=task_id,
                thread_id=thread_id,
                user_id=request.user_id,
                query=request.query.strip(),
                document_id=document_id,
                status="queued",
                current_phase="queued",
                findings_json=[],
                citations_json=[],
                execution_trace_json=[],
            )
        )
        repo.append_log(task.id, step_name="queued", status="completed", detail="Research task queued.")

        if request.run_async and background_tasks is not None:
            background_tasks.add_task(self.execute_task, task.id)
        else:
            self.execute_task(task.id)
            db.refresh(task)

        return ResearchTaskCreatedResponse(
            task_id=task.id,
            thread_id=task.thread_id,
            status=task.status,
            document_id=task.document_id,
        )

    def execute_task(self, task_id: str) -> None:
        """Stream LangGraph node updates and persist progress/results to PostgreSQL."""
        session = self.session_factory()
        repo = ResearchTaskRepository(session)
        task = repo.get_by_id(task_id)
        if task is None:
            session.close()
            raise ResearchAssistantError(f"Research task '{task_id}' not found.")

        try:
            repo.update_progress(task, status="running", current_phase="starting")
            repo.append_log(task_id, step_name="starting", status="running", detail="Workflow started.")

            with self._open_persistence() as (checkpointer, store):
                graph = build_research_graph(checkpointer=checkpointer, store=store)
                initial_state: ResearchGraphState = {
                    "query": task.query,
                    "user_id": task.user_id,
                    "document_id": task.document_id,
                    "findings": [],
                    "execution_trace": [],
                    "plan_attempts": 0,
                    "research_rounds": 0,
                    "revision_count": 0,
                    "max_plan_attempts": 3,
                    "max_research_rounds": 2,
                    "max_revisions": 2,
                }
                config = {"configurable": {"thread_id": task.thread_id}}

                accumulated_findings: list[dict] = []
                accumulated_trace: list[str] = []

                for update in graph.stream(initial_state, config=config, stream_mode="updates"):
                    for node_name, node_output in update.items():
                        if not isinstance(node_output, dict):
                            continue

                        trace_items = list(node_output.get("execution_trace") or [])
                        accumulated_trace.extend(trace_items)

                        new_findings = _serialize_item(node_output.get("findings") or [])
                        if isinstance(new_findings, list) and new_findings:
                            accumulated_findings.extend(new_findings)

                        plan_json = _serialize_item(node_output.get("plan")) if "plan" in node_output else None
                        analysis_json = (
                            _serialize_item(node_output.get("analysis"))
                            if "analysis" in node_output and node_output.get("analysis") is not None
                            else None
                        )
                        report_text = node_output.get("draft_answer")
                        citations_json = (
                            _serialize_item(node_output.get("citations"))
                            if "citations" in node_output
                            else None
                        )
                        evaluation_obj = node_output.get("evaluation")
                        evaluation_json = (
                            _serialize_item(evaluation_obj) if evaluation_obj is not None else None
                        )
                        evaluation_score = (
                            float(evaluation_obj.score)
                            if evaluation_obj is not None and hasattr(evaluation_obj, "score")
                            else None
                        )

                        phase = node_output.get("status") or node_name
                        repo.update_progress(
                            task,
                            status="running",
                            current_phase=phase,
                            plan_json=plan_json,
                            findings_json=accumulated_findings if new_findings else None,
                            analysis_json=analysis_json,
                            report_text=report_text,
                            citations_json=citations_json,
                            evaluation_json=evaluation_json,
                            evaluation_score=evaluation_score,
                            execution_trace_json=accumulated_trace,
                        )
                        repo.append_log(
                            task_id,
                            step_name=node_name,
                            status="completed",
                            detail="; ".join(trace_items) or f"Completed {node_name}",
                        )

                snapshot = graph.get_state(config)
                final_values = snapshot.values or {}
                final_status = str(final_values.get("status") or "completed")
                repo.update_progress(
                    task,
                    status=final_status,
                    current_phase=final_status,
                    report_text=final_values.get("draft_answer") or task.report_text,
                    citations_json=_serialize_item(final_values.get("citations"))
                    if final_values.get("citations") is not None
                    else task.citations_json,
                    evaluation_json=_serialize_item(final_values.get("evaluation"))
                    if final_values.get("evaluation") is not None
                    else task.evaluation_json,
                    execution_trace_json=accumulated_trace,
                    mark_completed=True,
                )
        except Exception as exc:
            logger.exception("Research task '%s' failed", task_id)
            repo.update_progress(
                task,
                status="failed",
                current_phase="failed",
                error_message=str(exc),
                mark_completed=True,
            )
            repo.append_log(task_id, step_name="failed", status="failed", detail=str(exc))
        finally:
            session.close()

    def get_task_detail(self, db: Session, task_id: str) -> ResearchTaskDetailResponse | None:
        """Fetch full task details and execution logs."""
        repo = ResearchTaskRepository(db)
        task = repo.get_by_id(task_id)
        if task is None:
            return None
        return ResearchTaskDetailResponse(
            task_id=task.id,
            thread_id=task.thread_id,
            user_id=task.user_id,
            query=task.query,
            document_id=task.document_id,
            status=task.status,
            current_phase=task.current_phase,
            plan=task.plan_json,
            findings=task.findings_json or [],
            analysis=task.analysis_json,
            report_text=task.report_text,
            citations=task.citations_json or [],
            evaluation=task.evaluation_json,
            evaluation_score=task.evaluation_score,
            execution_trace=task.execution_trace_json or [],
            logs=[ExecutionLogEntryResponse.model_validate(log) for log in task.logs],
            error_message=task.error_message,
            created_at=task.created_at,
            updated_at=task.updated_at,
            completed_at=task.completed_at,
        )

    def list_history(
        self,
        db: Session,
        *,
        user_id: str | None = None,
        limit: int = 50,
    ) -> list[ResearchTaskSummaryResponse]:
        """List recent research tasks for history display."""
        tasks = ResearchTaskRepository(db).list_by_user(user_id=user_id, limit=limit)
        return [
            ResearchTaskSummaryResponse(
                task_id=t.id,
                user_id=t.user_id,
                query=t.query,
                status=t.status,
                current_phase=t.current_phase,
                evaluation_score=t.evaluation_score,
                created_at=t.created_at,
                completed_at=t.completed_at,
            )
            for t in tasks
        ]

    def _open_persistence(self) -> AbstractContextManager[tuple[Any, Any]]:
        if self.persistence_factory is not None:
            return self.persistence_factory()

        settings = get_settings()
        if settings.APP_ENV == "test":
            return open_in_memory_persistence()

        return _SafePostgresPersistence(settings.psycopg_database_url)


class _SafePostgresPersistence(AbstractContextManager[tuple[Any, Any]]):
    """Uses PostgresSaver/PostgresStore when reachable, falling back cleanly if unavailable."""

    def __init__(self, db_uri: str) -> None:
        self.db_uri = db_uri
        self._inner: AbstractContextManager[tuple[Any, Any]] | None = None

    def __enter__(self) -> tuple[Any, Any]:
        try:
            self._inner = open_postgres_persistence(self.db_uri)
            return self._inner.__enter__()
        except Exception as exc:
            logger.warning(
                "Postgres LangGraph persistence unavailable (%s); falling back to in-memory persistence.",
                exc,
            )
            self._inner = open_in_memory_persistence()
            return self._inner.__enter__()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._inner is not None:
            self._inner.__exit__(exc_type, exc_val, exc_tb)
