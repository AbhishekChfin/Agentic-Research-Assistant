"""Unified MemoryManager coordinating KV working memory and PostgreSQL persistent memory."""

from __future__ import annotations

from contextlib import AbstractContextManager, contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from app.agents.state import ResearchGraphState, create_initial_state, merge_findings
from app.core.config import get_settings
from app.core.logging import get_logger
from app.schemas.agent import EvidenceItem

logger = get_logger(__name__)
_SETUP_DONE_URIS: set[str] = set()


class MemoryManager:
    """Coordinates working memory (KV state policies) and persistent memory (Postgres)."""

    def __init__(
        self,
        *,
        max_working_findings: int | None = None,
        max_user_memories: int | None = None,
        min_save_score: float | None = None,
    ) -> None:
        settings = get_settings()
        self.max_working_findings = (
            max_working_findings
            if max_working_findings is not None
            else settings.MAX_WORKING_FINDINGS
        )
        self.max_user_memories = (
            max_user_memories
            if max_user_memories is not None
            else settings.MAX_USER_MEMORIES
        )
        self.min_save_score = (
            min_save_score if min_save_score is not None else settings.MIN_MEMORY_SAVE_SCORE
        )

    # ── Working Memory (KV State & Context Policies) ─────────────────

    def init_working_state(
        self,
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
        """Build a clean initial key-value working state for a workflow run."""
        return create_initial_state(
            query,
            user_id=user_id,
            document_id=document_id,
            document_name=document_name,
            direct_context=direct_context,
            initial_findings=initial_findings,
            max_plan_attempts=max_plan_attempts,
            max_research_rounds=max_research_rounds,
            max_revisions=max_revisions,
        )

    @staticmethod
    def get_kv(state: ResearchGraphState, key: str, default: Any = None) -> Any:
        """Read a key from the ephemeral KV working scratchpad."""
        return (state.get("scratchpad") or {}).get(key, default)

    @staticmethod
    def set_kv(key: str, value: Any) -> dict[str, dict[str, Any]]:
        """Produce a LangGraph state diff updating one KV working-memory key."""
        return {"scratchpad": {key: value}}

    @staticmethod
    def set_kv_many(items: dict[str, Any]) -> dict[str, dict[str, Any]]:
        """Produce a LangGraph state diff updating multiple KV working-memory keys."""
        return {"scratchpad": dict(items)}

    def merge_working_findings(
        self,
        existing: list[EvidenceItem] | None,
        incoming: list[EvidenceItem] | None,
    ) -> list[EvidenceItem]:
        """Deduplicate and bound working-memory findings."""
        merged = merge_findings(existing, incoming)
        return merged[: self.max_working_findings]

    def select_evidence_context(self, findings: list[EvidenceItem]) -> list[EvidenceItem]:
        """Select highest-signal evidence items within working-memory budget."""
        if len(findings) <= self.max_working_findings:
            return findings
        return sorted(findings, key=lambda x: x.confidence, reverse=True)[
            : self.max_working_findings
        ]

    # ── Persistent Memory (PostgreSQL Checkpointer + Store) ──────────

    @staticmethod
    def namespace(user_id: str) -> tuple[str, ...]:
        """Return the LangGraph Store namespace for a user's long-term research memory."""
        return ("users", user_id or "default", "research_memory")

    def load_user_memory(
        self,
        store: BaseStore | None,
        user_id: str,
        query: str,
        limit: int | None = None,
    ) -> list[str]:
        """Retrieve relevant prior research summaries from persistent user memory."""
        if store is None:
            return []
        effective_limit = limit if limit is not None else self.max_user_memories
        ns = self.namespace(user_id)
        try:
            items = store.search(ns, query=query, limit=effective_limit)
        except Exception:
            items = store.search(ns, limit=effective_limit)

        memories: list[str] = []
        for item in items:
            val = getattr(item, "value", None) or {}
            topic = val.get("query") or val.get("topic") or ""
            summary = val.get("summary") or ""
            if topic or summary:
                memories.append(f"Past query: {topic} | Key takeaway: {summary}")
        return memories

    def promote_to_long_term(
        self,
        store: BaseStore | None,
        state: ResearchGraphState,
        *,
        thread_id: str = "",
    ) -> bool:
        """Promote validated findings from working memory into persistent user memory.

        Returns True if persisted, False if skipped by quality/completeness policy.
        """
        if store is None:
            return False

        summary = (state.get("draft_answer") or "").strip()
        if not summary or state.get("status") == "failed":
            return False

        evaluation = state.get("evaluation")
        if evaluation is not None and float(evaluation.score) < self.min_save_score:
            logger.info(
                "Skipping long-term memory promotion (score=%.2f < %.2f)",
                evaluation.score,
                self.min_save_score,
            )
            return False

        user_id = state.get("user_id") or "default"
        sources = [c.url or c.title for c in state.get("citations", [])][:10]
        key = thread_id or f"mem-{int(datetime.now(timezone.utc).timestamp())}"
        payload: dict[str, Any] = {
            "query": state.get("query", ""),
            "summary": summary[:600],
            "sources": sources,
            "score": float(evaluation.score) if evaluation is not None else None,
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }
        store.put(self.namespace(user_id), key, payload)
        return True

    def open_persistence(
        self,
        *,
        use_postgres: bool = True,
        db_uri: str | None = None,
    ) -> AbstractContextManager[tuple[BaseCheckpointSaver, BaseStore]]:
        """Open checkpointer + store (PostgreSQL when available, in-memory fallback otherwise)."""
        if not use_postgres:
            return open_in_memory_persistence()
        uri = db_uri or get_settings().psycopg_database_url
        return _SafePostgresPersistence(uri)


class _SafePostgresPersistence(AbstractContextManager[tuple[BaseCheckpointSaver, BaseStore]]):
    """Uses PostgresSaver/PostgresStore when reachable, falling back cleanly if unavailable."""

    def __init__(self, db_uri: str) -> None:
        self.db_uri = db_uri
        self._inner: AbstractContextManager[tuple[BaseCheckpointSaver, BaseStore]] | None = None

    def __enter__(self) -> tuple[BaseCheckpointSaver, BaseStore]:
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


def get_memory_manager() -> MemoryManager:
    """Create a MemoryManager configured from current settings."""
    return MemoryManager()


def memory_namespace(user_id: str) -> tuple[str, ...]:
    """Return the LangGraph Store namespace for a user's long-term research memory."""
    return MemoryManager.namespace(user_id)


def read_user_memory(store: BaseStore | None, user_id: str, query: str, limit: int = 5) -> list[str]:
    """Retrieve prior research memory entries for a user from LangGraph Store."""
    return MemoryManager(max_user_memories=limit).load_user_memory(
        store, user_id=user_id, query=query, limit=limit
    )


def write_user_memory(
    store: BaseStore | None,
    *,
    user_id: str,
    run_id: str,
    query: str,
    summary: str,
    sources: list[str] | None = None,
) -> None:
    """Persist a completed research summary into the user's long-term LangGraph Store."""
    if store is None:
        return
    key = run_id or f"mem-{int(datetime.now(timezone.utc).timestamp())}"
    payload: dict[str, Any] = {
        "query": query,
        "summary": summary[:600],
        "sources": (sources or [])[:10],
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }
    store.put(MemoryManager.namespace(user_id), key, payload)


@contextmanager
def open_postgres_persistence(
    db_uri: str | None = None,
) -> Iterator[tuple[BaseCheckpointSaver, BaseStore]]:
    """Open PostgreSQL-backed LangGraph checkpointer and store, setting up tables idempotently once."""
    from langgraph.checkpoint.postgres import PostgresSaver
    from langgraph.store.postgres import PostgresStore

    uri = db_uri or get_settings().psycopg_database_url
    with (
        PostgresSaver.from_conn_string(uri) as checkpointer,
        PostgresStore.from_conn_string(uri) as store,
    ):
        if uri not in _SETUP_DONE_URIS:
            checkpointer.setup()
            store.setup()
            _SETUP_DONE_URIS.add(uri)
            logger.info("Initialized LangGraph PostgresSaver and PostgresStore")
        yield checkpointer, store


def ensure_langgraph_persistence_setup(db_uri: str | None = None) -> None:
    """Initialize LangGraph PostgresSaver and PostgresStore tables once at app startup."""
    with open_postgres_persistence(db_uri):
        pass


@contextmanager
def open_in_memory_persistence() -> Iterator[tuple[BaseCheckpointSaver, BaseStore]]:
    """Open in-memory LangGraph checkpointer and store (for tests or DB-less runs)."""
    yield InMemorySaver(), InMemoryStore()
