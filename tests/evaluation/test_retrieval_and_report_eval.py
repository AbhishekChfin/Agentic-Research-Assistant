"""Phase 6 evaluation tests: retrieval quality (Precision@k, Recall@k, MRR) and report grounding."""

from __future__ import annotations

import math
from unittest.mock import patch

from qdrant_client import QdrantClient

from app.core.config import Settings
from app.evaluation.experiments import (
    compute_report_grounding,
    compute_retrieval_metrics,
    load_retrieval_eval_dataset,
)
from app.integrations.vector_store.faiss_store import FaissVectorStore
from app.schemas.agent import EvidenceItem
from app.services.document_service import DocumentService


def _bow_embed(text: str, vocab: list[str]) -> list[float]:
    lowered = text.lower()
    vec = [float(lowered.count(term)) for term in vocab]
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def test_retrieval_quality_precision_recall_and_mrr() -> None:
    docs, queries = load_retrieval_eval_dataset()
    vocab = [
        "langgraph",
        "parallel",
        "checkpointing",
        "send",
        "qdrant",
        "bge",
        "document_id",
        "cosine",
        "pymupdf",
        "pdf",
        "token",
        "chunking",
    ]

    memory_qdrant = QdrantClient(":memory:")
    faiss_store = FaissVectorStore(dimension=len(vocab))
    eval_settings = Settings(
        _env_file=None,
        EMBEDDING_DIM=len(vocab),
        QDRANT_COLLECTION_NAME="eval_docs",
        DIRECT_CONTEXT_TOKEN_THRESHOLD=0,
        MAX_DOCUMENT_TOKENS=10_000,
    )

    doc_id_to_key: dict[str, str] = {}
    with (
        patch("app.services.pdf_processor.get_settings", return_value=eval_settings),
        patch("app.services.document_service.get_settings", return_value=eval_settings),
        patch("app.integrations.vector_store.qdrant.get_settings", return_value=eval_settings),
        patch("app.integrations.vector_store.qdrant.get_qdrant_client", return_value=memory_qdrant),
        patch(
            "app.services.document_service.embed_texts",
            side_effect=lambda texts: [_bow_embed(t, vocab) for t in texts],
        ),
        patch(
            "app.services.document_service.embed_query",
            side_effect=lambda q: _bow_embed(q, vocab),
        ),
    ):
        service = DocumentService(db=None, faiss_store=faiss_store)
        for doc in docs:
            res = service.ingest_text(title=doc["title"], text=doc["text"])
            doc_id_to_key[res.document_id] = doc["doc_key"]

        qdrant_pairs: list[tuple[list[str], list[str]]] = []
        faiss_pairs: list[tuple[list[str], list[str]]] = []
        for sample in queries:
            q_hits = service.retrieve(sample.query, top_k=1, backend="qdrant")
            f_hits = service.retrieve(sample.query, top_k=1, backend="faiss")
            qdrant_pairs.append(([doc_id_to_key[h.document_id] for h in q_hits], sample.expected_doc_keys))
            faiss_pairs.append(([doc_id_to_key[h.document_id] for h in f_hits], sample.expected_doc_keys))

    q_metrics = compute_retrieval_metrics(qdrant_pairs, k=1)
    f_metrics = compute_retrieval_metrics(faiss_pairs, k=1)

    assert q_metrics.precision_at_k == 1.0
    assert q_metrics.recall_at_k == 1.0
    assert q_metrics.mrr == 1.0
    assert f_metrics.mrr == 1.0


def test_report_grounding_metrics() -> None:
    findings = [
        EvidenceItem(
            subtask_id="s1",
            claim="LangGraph supports parallel Send.",
            source_title="LangGraph Orchestration Guide",
            source_url="https://example.org/langgraph",
            confidence=0.9,
            source_type="web",
        ),
        EvidenceItem(
            subtask_id="s2",
            claim="Qdrant supports filtering.",
            source_title="Qdrant Vector Search Notes",
            source_url="https://example.org/qdrant",
            confidence=0.88,
            source_type="rag",
        ),
    ]
    report = (
        "## Executive Summary\n"
        "According to the LangGraph Orchestration Guide and Qdrant Vector Search Notes, "
        "parallel execution and filtered retrieval work together cleanly."
    )
    grounding = compute_report_grounding(report, findings)
    assert grounding.has_non_empty_report is True
    assert grounding.grounded_sources == 2
    assert grounding.grounding_ratio == 1.0
