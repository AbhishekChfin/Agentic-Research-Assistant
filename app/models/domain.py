"""Domain models representing research runs and saved reports."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class ResearchTaskSummary:
    """Lightweight summary view of a research task for history lists."""

    id: str
    user_id: str
    query: str
    status: str
    current_phase: str
    evaluation_score: float | None
    created_at: datetime
    completed_at: datetime | None = None
    citations_count: int = 0
    errors: list[str] = field(default_factory=list)
