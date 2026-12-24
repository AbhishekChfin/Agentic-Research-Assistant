"""Unit tests for MemoryManager (KV working memory + persistent store policies)."""

from __future__ import annotations

from unittest.mock import patch

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from app.agents.state import merge_findings, merge_scratchpad
from app.core.config import Settings
from app.integrations.database.memory import MemoryManager
from app.schemas.agent import Citation, EvaluationResult, EvidenceItem


def test_working_memory_kv_scratchpad_merge_and_delete() -> None:
    mgr = MemoryManager()
    state = mgr.init_working_state("Test query", user_id="u1")
    assert state["scratchpad"] == {}

    diff1 = mgr.set_kv_many({"step": "planning", "subtask_count": 3})
    merged1 = merge_scratchpad(state["scratchpad"], diff1["scratchpad"])
    assert merged1 == {"step": "planning", "subtask_count": 3}

    diff2 = mgr.set_kv("step", None)
    merged2 = merge_scratchpad(merged1, diff2["scratchpad"])
    assert merged2 == {"subtask_count": 3}
    assert mgr.get_kv({"scratchpad": merged2}, "subtask_count") == 3
    assert mgr.get_kv({"scratchpad": merged2}, "missing", "fallback") == "fallback"


def test_merge_findings_deduplicates_and_caps() -> None:
    bounded_settings = Settings(_env_file=None, MAX_WORKING_FINDINGS=2)
    f1 = EvidenceItem(
        subtask_id="s1",
        claim="Claim A",
        source_title="Src A",
        source_url="https://a.example",
        confidence=0.7,
    )
    f1_dup = EvidenceItem(
        subtask_id="s2",
        claim="Claim A",
        source_title="Src A",
        source_url="https://a.example",
        confidence=0.7,
    )
    f2 = EvidenceItem(
        subtask_id="s2",
        claim="Claim B",
        source_title="Src B",
        source_url="https://b.example",
        confidence=0.95,
    )
    f3 = EvidenceItem(
        subtask_id="s3",
        claim="Claim C",
        source_title="Src C",
        source_url="https://c.example",
        confidence=0.85,
    )

    with patch("app.agents.state.get_settings", return_value=bounded_settings):
        merged = merge_findings([f1], [f1_dup, f2, f3])

    assert len(merged) == 2
    assert [m.source_title for m in merged] == ["Src B", "Src C"]


def test_promote_to_long_term_enforces_quality_policy() -> None:
    mgr = MemoryManager(min_save_score=0.7, max_user_memories=3)
    store = InMemoryStore()

    # Empty or failed run is skipped
    assert mgr.promote_to_long_term(store, {"query": "q", "draft_answer": ""}, thread_id="t0") is False
    assert (
        mgr.promote_to_long_term(
            store,
            {"query": "q", "draft_answer": "bad", "status": "failed"},
            thread_id="t1",
        )
        is False
    )

    # Low evaluation score (< min_save_score) is skipped
    low_eval = EvaluationResult(passed=False, score=0.45, summary="weak", confidence=0.8)
    assert (
        mgr.promote_to_long_term(
            store,
            {
                "query": "Low score topic",
                "user_id": "alice",
                "draft_answer": "Incomplete answer",
                "evaluation": low_eval,
            },
            thread_id="t2",
        )
        is False
    )
    assert mgr.load_user_memory(store, "alice", "Low score topic") == []

    # High evaluation score is promoted to persistent user memory
    high_eval = EvaluationResult(passed=True, score=0.91, summary="solid", confidence=0.92)
    saved = mgr.promote_to_long_term(
        store,
        {
            "query": "Good topic",
            "user_id": "alice",
            "draft_answer": "Verified research summary.",
            "citations": [Citation(title="Paper 1", url="https://arxiv.org/abs/1", source_type="arxiv")],
            "evaluation": high_eval,
            "status": "completed",
        },
        thread_id="t3",
    )
    assert saved is True
    loaded = mgr.load_user_memory(store, "alice", "Good topic")
    assert len(loaded) == 1
    assert "Good topic" in loaded[0]


def test_open_persistence_in_memory_mode() -> None:
    mgr = MemoryManager()
    with mgr.open_persistence(use_postgres=False) as (checkpointer, store):
        assert isinstance(checkpointer, InMemorySaver)
        assert isinstance(store, InMemoryStore)
