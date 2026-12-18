"""Retrieval quality and report grounding evaluation helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from app.schemas.agent import EvidenceItem

DEFAULT_EVAL_DATASET = Path(__file__).resolve().parent / "datasets" / "retrieval_eval.json"


class RetrievalMetrics(BaseModel):
    """Aggregate retrieval quality metrics across evaluation queries."""

    k: int
    total_queries: int
    precision_at_k: float = Field(ge=0.0, le=1.0)
    recall_at_k: float = Field(ge=0.0, le=1.0)
    mrr: float = Field(ge=0.0, le=1.0)


class ReportGroundingMetrics(BaseModel):
    """Report citation and evidence grounding check."""

    total_findings: int
    grounded_sources: int
    grounding_ratio: float = Field(ge=0.0, le=1.0)
    has_non_empty_report: bool


@dataclass(frozen=True)
class EvalSample:
    """Single query/ground-truth pair for retrieval evaluation."""

    query: str
    expected_doc_keys: list[str]


def load_retrieval_eval_dataset(path: Path = DEFAULT_EVAL_DATASET) -> tuple[list[dict], list[EvalSample]]:
    """Load synthetic documents and evaluation queries from JSON."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    docs = list(payload.get("documents", []))
    queries = [
        EvalSample(query=q["query"], expected_doc_keys=list(q["expected_doc_keys"]))
        for q in payload.get("queries", [])
    ]
    return docs, queries


def compute_retrieval_metrics(
    results_per_query: list[tuple[list[str], list[str]]],
    *,
    k: int = 2,
) -> RetrievalMetrics:
    """Compute Precision@k, Recall@k, and MRR over (retrieved_keys, expected_keys) pairs."""
    if not results_per_query:
        return RetrievalMetrics(k=k, total_queries=0, precision_at_k=0.0, recall_at_k=0.0, mrr=0.0)

    precisions: list[float] = []
    recalls: list[float] = []
    reciprocal_ranks: list[float] = []

    for retrieved, expected in results_per_query:
        top_k = retrieved[:k]
        expected_set = set(expected)
        hits = [item for item in top_k if item in expected_set]

        precisions.append(len(set(hits)) / max(1, len(top_k)))
        recalls.append(len(set(hits)) / max(1, len(expected_set)))

        rr = 0.0
        for rank, item in enumerate(top_k, start=1):
            if item in expected_set:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)

    n = len(results_per_query)
    return RetrievalMetrics(
        k=k,
        total_queries=n,
        precision_at_k=sum(precisions) / n,
        recall_at_k=sum(recalls) / n,
        mrr=sum(reciprocal_ranks) / n,
    )


def compute_report_grounding(
    report_text: str,
    findings: list[EvidenceItem],
) -> ReportGroundingMetrics:
    """Verify how many collected evidence sources are referenced in the generated report."""
    lowered = report_text.lower()
    unique_titles = {item.source_title for item in findings if item.source_title}
    grounded = sum(1 for title in unique_titles if title.lower() in lowered)
    total = len(unique_titles)
    return ReportGroundingMetrics(
        total_findings=len(findings),
        grounded_sources=grounded,
        grounding_ratio=(grounded / total) if total else 0.0,
        has_non_empty_report=bool(report_text.strip()),
    )
