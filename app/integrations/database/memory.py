"""LangGraph PostgreSQL checkpointer and long-term user memory store."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)


def memory_namespace(user_id: str) -> tuple[str, ...]:
    """Return the LangGraph Store namespace for a user's long-term research memory."""
    return ("users", user_id or "default", "research_memory")


def read_user_memory(store: BaseStore | None, user_id: str, query: str, limit: int = 5) -> list[str]:
    """Retrieve prior research memory entries for a user from LangGraph Store."""
    if store is None:
        return []
    try:
        items = store.search(memory_namespace(user_id), query=query, limit=limit)
    except Exception:
        # Fallback if store backend does not support semantic query filtering
        items = store.search(memory_namespace(user_id), limit=limit)

    memories: list[str] = []
    for item in items:
        val = getattr(item, "value", None) or {}
        topic = val.get("query") or val.get("topic") or ""
        summary = val.get("summary") or ""
        if topic or summary:
            memories.append(f"Past query: {topic} | Key takeaway: {summary}")
    return memories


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
    store.put(memory_namespace(user_id), key, payload)


@contextmanager
def open_postgres_persistence(
    db_uri: str | None = None,
) -> Iterator[tuple[BaseCheckpointSaver, BaseStore]]:
    """Open PostgreSQL-backed LangGraph checkpointer and store, setting up tables idempotently."""
    from langgraph.checkpoint.postgres import PostgresSaver
    from langgraph.store.postgres import PostgresStore

    uri = db_uri or get_settings().psycopg_database_url
    with (
        PostgresSaver.from_conn_string(uri) as checkpointer,
        PostgresStore.from_conn_string(uri) as store,
    ):
        checkpointer.setup()
        store.setup()
        logger.info("Initialized LangGraph PostgresSaver and PostgresStore")
        yield checkpointer, store


@contextmanager
def open_in_memory_persistence() -> Iterator[tuple[BaseCheckpointSaver, BaseStore]]:
    """Open in-memory LangGraph checkpointer and store (for tests or DB-less runs)."""
    yield InMemorySaver(), InMemoryStore()
