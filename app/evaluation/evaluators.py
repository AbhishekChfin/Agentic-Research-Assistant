"""Judge / Evaluator agent logic for assessing research report quality."""

from __future__ import annotations

from app.agents.prompts import JUDGE_PROMPT
from app.core.exceptions import LLMInvocationError
from app.integrations.llm import get_judge_llm
from app.schemas.agent import AnalysisReport, EvaluationResult, EvidenceItem, ResearchPlan


def format_evidence_for_prompt(findings: list[EvidenceItem]) -> str:
    """Format evidence items into a compact, citation-rich text block."""
    if not findings:
        return "No evidence was collected."
    lines: list[str] = []
    for idx, item in enumerate(findings, start=1):
        source_tag = item.source_type or "unknown"
        lines.append(
            f"[{idx}] ({source_tag}) {item.claim}\n"
            f"    Title: {item.source_title}\n"
            f"    URL: {item.source_url or 'N/A'}\n"
            f"    Confidence: {item.confidence:.2f}"
        )
    return "\n".join(lines)


def evaluate_report(
    *,
    query: str,
    answer: str,
    plan: ResearchPlan,
    findings: list[EvidenceItem],
    analysis: AnalysisReport | None = None,
) -> EvaluationResult:
    """Run the Judge LLM with structured output to evaluate the final report."""
    llm = get_judge_llm()
    prompt = JUDGE_PROMPT.format(
        query=query,
        plan=plan.model_dump_json(indent=2),
        analysis=analysis.model_dump_json(indent=2) if analysis else "No analysis available.",
        evidence=format_evidence_for_prompt(findings),
        answer=answer,
    )
    try:
        structured_llm = llm.with_structured_output(EvaluationResult)
        result = structured_llm.invoke(prompt)
    except Exception as exc:
        raise LLMInvocationError(f"Judge evaluation failed: {exc}") from exc

    if not isinstance(result, EvaluationResult):
        raise LLMInvocationError(f"Expected EvaluationResult, got {type(result).__name__}")
    return result
