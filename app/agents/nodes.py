"""LangGraph node implementations for the centralized multi-agent research workflow."""

from typing import Any, Optional

from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore

from app.agents.prompts import (
    ANALYST_PROMPT,
    PLANNER_PROMPT,
    RESEARCHER_TOOL_PROMPT,
    SUMMARIZER_PROMPT,
)
from app.agents.state import ResearchGraphState, SubtaskWorkerInput
from app.core.exceptions import ExternalToolError, LLMInvocationError
from app.core.logging import get_logger
from app.evaluation.evaluators import evaluate_report, format_evidence_for_prompt
from app.integrations.database.memory import get_memory_manager
from app.integrations.llm import (
    get_analyst_llm,
    get_planner_llm,
    get_researcher_llm,
    get_summarizer_llm,
)
from app.schemas.agent import AnalysisReport, Citation, EvidenceItem, ResearchPlan
from app.schemas.tool_schemas import Evidence
from app.tools.tool_registry import execute_mode_search, get_tool_by_name, get_tool_for_mode

logger = get_logger(__name__)


def _extract_text_content(content: Any) -> str:
    """Normalize LangChain AIMessage.content (str or list of content blocks) to text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts).strip()
    return str(content).strip()


def _deduplicate_citations(findings: list[EvidenceItem]) -> list[Citation]:
    seen: set[tuple[str, str]] = set()
    citations: list[Citation] = []
    for item in findings:
        key = (item.source_title, item.source_url)
        if key in seen:
            continue
        seen.add(key)
        citations.append(
            Citation(
                title=item.source_title,
                url=item.source_url,
                source_type=item.source_type,
            )
        )
    return citations


def memory_reader_node(state: ResearchGraphState, store: Optional[BaseStore] = None) -> dict:
    """Load relevant past research memory for the user before planning."""
    user_id = state.get("user_id") or "default"
    mgr = get_memory_manager()
    memories = mgr.load_user_memory(store, user_id=user_id, query=state["query"])
    return {
        "user_memory": memories,
        **mgr.set_kv("loaded_memory_count", len(memories)),
        "execution_trace": [f"memory_reader: loaded {len(memories)} memory item(s)"],
    }


def orchestrator_node(state: ResearchGraphState) -> dict:
    """Central Orchestrator deciding the next agent step based on current graph state."""
    plan = state.get("plan")
    plan_valid = state.get("plan_valid", False)
    plan_attempts = state.get("plan_attempts", 0)
    max_plan_attempts = state.get("max_plan_attempts", 3)
    research_rounds = state.get("research_rounds", 0)
    max_research_rounds = state.get("max_research_rounds", 2)
    analysis = state.get("analysis")
    draft_answer = state.get("draft_answer", "")
    evaluation = state.get("evaluation")
    revision_count = state.get("revision_count", 0)
    max_revisions = state.get("max_revisions", 2)

    if not plan_valid or plan is None:
        if plan_attempts >= max_plan_attempts:
            return {
                "next_step": "end",
                "status": "failed",
                "execution_trace": ["orchestrator: exceeded max plan attempts -> end"],
            }
        return {
            "next_step": "planner",
            "status": "planning",
            "execution_trace": ["orchestrator -> planner"],
        }

    if research_rounds == 0:
        return {
            "next_step": "research",
            "status": "researching",
            "execution_trace": [f"orchestrator -> parallel research ({len(plan.subtasks)} subtasks)"],
        }

    if analysis is None:
        return {
            "next_step": "analyst",
            "status": "analyzing",
            "execution_trace": ["orchestrator -> analyst"],
        }

    if (
        analysis.needs_more_research
        and analysis.follow_up_query
        and research_rounds < max_research_rounds
    ):
        return {
            "next_step": "follow_up_research",
            "status": "researching",
            "execution_trace": ["orchestrator -> follow_up_research"],
        }

    if not draft_answer:
        return {
            "next_step": "summarizer",
            "status": "summarizing",
            "execution_trace": ["orchestrator -> summarizer"],
        }

    if evaluation is None:
        return {
            "next_step": "judge",
            "status": "evaluating",
            "execution_trace": ["orchestrator -> judge"],
        }

    if not evaluation.passed and revision_count < max_revisions:
        return {
            "next_step": "summarizer",
            "status": "revising",
            "execution_trace": ["orchestrator -> summarizer (revision)"],
        }

    return {
        "next_step": "memory_writer",
        "status": "finalizing",
        "execution_trace": ["orchestrator -> memory_writer"],
    }


def planner_node(state: ResearchGraphState) -> dict:
    """Planner agent decomposing the research query into 1-4 structured subtasks."""
    llm = get_planner_llm()
    doc_id = state.get("document_id")
    direct_context = (state.get("direct_context") or "").strip()
    doc_name = state.get("document_name") or doc_id or "uploaded document"

    if direct_context:
        doc_context = (
            f"The full text of '{doc_name}' is already loaded in working context (direct-context mode). "
            "Do NOT schedule a 'rag' subtask for it; choose 'web', 'arxiv', or 'wikipedia' if external context helps.\n\n"
            f"Document content preview:\n{direct_context[:1500]}"
        )
    elif doc_id:
        doc_context = (
            f"A large user document (document_id={doc_id}) is indexed in Qdrant; include at least one 'rag' subtask."
        )
    else:
        doc_context = "No specific document ID was forced; use 'rag' only if local uploaded docs are relevant."
    memories = state.get("user_memory") or ["None"]
    feedback = state.get("validation_feedback") or ["No previous validation errors."]

    prompt = PLANNER_PROMPT.format(
        query=state["query"],
        document_context=doc_context,
        user_memory="\n".join(memories),
        validation_feedback="\n".join(feedback),
    )

    try:
        structured_llm = llm.with_structured_output(ResearchPlan)
        plan = structured_llm.invoke(prompt)
    except Exception as exc:
        raise LLMInvocationError(f"Planner agent failed: {exc}") from exc

    if not isinstance(plan, ResearchPlan):
        raise LLMInvocationError(f"Expected ResearchPlan, got {type(plan).__name__}")

    attempts = state.get("plan_attempts", 0) + 1
    return {
        "plan": plan,
        "plan_attempts": attempts,
        "execution_trace": [f"planner: generated {len(plan.subtasks)} subtask(s) (attempt {attempts})"],
    }


def validate_plan_node(state: ResearchGraphState) -> dict:
    """Validate the generated ResearchPlan against structural and domain rules."""
    plan = state.get("plan")
    errors: list[str] = []

    if plan is None or not plan.subtasks:
        errors.append("Plan must include at least 1 subtask.")
    else:
        if len(plan.subtasks) > 4:
            errors.append("Plan exceeds maximum budget of 4 subtasks.")
        ids = [s.id for s in plan.subtasks]
        if len(ids) != len(set(ids)):
            errors.append("Subtask IDs must be unique.")
        if state.get("document_id") and not state.get("direct_context") and not any(
            s.mode == "rag" for s in plan.subtasks
        ):
            errors.append("A document_id is attached; include at least one 'rag' subtask.")

    is_valid = len(errors) == 0
    return {
        "plan_valid": is_valid,
        "validation_feedback": errors,
        "execution_trace": [
            "validate_plan: passed" if is_valid else f"validate_plan: failed ({'; '.join(errors)})"
        ],
    }


def _to_evidence_items(subtask_id: str, raw_items: list[Any]) -> list[EvidenceItem]:
    items: list[EvidenceItem] = []
    for raw in raw_items:
        if isinstance(raw, Evidence):
            data = raw.model_dump()
        elif isinstance(raw, dict):
            data = raw
        else:
            continue
        items.append(EvidenceItem(subtask_id=subtask_id, **data))
    return items


def research_worker_node(state: SubtaskWorkerInput) -> dict:
    """Execute one research subtask via LangChain tool calling with direct fallback."""
    subtask = state["subtask"]
    document_id = state.get("document_id")
    tool_obj = get_tool_for_mode(subtask.mode)

    raw_results: list[Any] = []
    used_tool_calling = False

    try:
        llm = get_researcher_llm().bind_tools([tool_obj])
        prompt = RESEARCHER_TOOL_PROMPT.format(
            subtask_id=subtask.id,
            mode=subtask.mode,
            task=subtask.task,
            document_id=document_id or "None",
            tool_name=tool_obj.name,
        )
        ai_msg = llm.invoke(prompt)
        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        for call in tool_calls:
            call_name = call.get("name", "")
            call_args = dict(call.get("args") or {})
            if subtask.mode == "rag" and document_id and "document_id" not in call_args:
                call_args["document_id"] = document_id
            selected_tool = get_tool_by_name(call_name)
            output = selected_tool.invoke(call_args)
            if isinstance(output, list):
                raw_results.extend(output)
                used_tool_calling = True
    except Exception as exc:
        logger.warning("Researcher tool-calling fallback for subtask '%s': %s", subtask.id, exc)

    if not raw_results:
        try:
            raw_results = execute_mode_search(
                subtask.mode,
                subtask.task,
                document_id=document_id,
            )
        except ExternalToolError as exc:
            logger.warning("Subtask '%s' (%s) failed: %s", subtask.id, subtask.mode, exc)
            return {
                "findings": [],
                "execution_trace": [f"research_worker[{subtask.id}:{subtask.mode}]: error ({exc})"],
            }

    evidence_items = _to_evidence_items(subtask.id, raw_results)
    mode_label = "tool-call" if used_tool_calling else "direct"
    return {
        "findings": evidence_items,
        "execution_trace": [
            f"research_worker[{subtask.id}:{subtask.mode}/{mode_label}]: {len(evidence_items)} item(s)"
        ],
    }


def research_aggregator_node(state: ResearchGraphState) -> dict:
    """Mark completion of a parallel research round and clear stale analysis."""
    rounds = state.get("research_rounds", 0) + 1
    return {
        "research_rounds": rounds,
        "analysis": None,
        "execution_trace": [
            f"research_aggregator: round {rounds} complete ({len(state.get('findings', []))} total findings)"
        ],
    }


def analyst_node(state: ResearchGraphState) -> dict:
    """Analyst agent synthesizing collected evidence and flagging critical gaps."""
    plan = state.get("plan")
    mgr = get_memory_manager()
    findings = mgr.select_evidence_context(state.get("findings", []))
    llm = get_analyst_llm()

    prompt = ANALYST_PROMPT.format(
        query=state["query"],
        plan=plan.model_dump_json(indent=2) if plan else "{}",
        evidence=format_evidence_for_prompt(findings),
    )

    try:
        structured_llm = llm.with_structured_output(AnalysisReport)
        report = structured_llm.invoke(prompt)
    except Exception as exc:
        raise LLMInvocationError(f"Analyst agent failed: {exc}") from exc

    if not isinstance(report, AnalysisReport):
        raise LLMInvocationError(f"Expected AnalysisReport, got {type(report).__name__}")

    return {
        "analysis": report,
        **mgr.set_kv_many(
            {
                "needs_more_research": report.needs_more_research,
                "gap_count": len(report.contradictions_or_gaps),
            }
        ),
        "execution_trace": [
            f"analyst: {len(report.key_insights)} insight(s), needs_more_research={report.needs_more_research}"
        ],
    }


def summarizer_node(state: ResearchGraphState) -> dict:
    """Summarizer agent writing a structured, citation-grounded research report."""
    plan = state.get("plan")
    mgr = get_memory_manager()
    findings = mgr.select_evidence_context(state.get("findings", []))
    analysis = state.get("analysis")
    prev_eval = state.get("evaluation")
    is_revision = prev_eval is not None and not prev_eval.passed

    judge_feedback = (
        f"Summary: {prev_eval.summary}\nIssues: {prev_eval.issues}\nMissing: {prev_eval.missing_evidence}"
        if is_revision
        else "No previous feedback (initial draft)."
    )

    llm = get_summarizer_llm()
    prompt = SUMMARIZER_PROMPT.format(
        query=state["query"],
        plan=plan.model_dump_json(indent=2) if plan else "{}",
        analysis=analysis.model_dump_json(indent=2) if analysis else "No analysis available.",
        evidence=format_evidence_for_prompt(findings),
        judge_feedback=judge_feedback,
    )

    try:
        response = llm.invoke(prompt)
    except Exception as exc:
        raise LLMInvocationError(f"Summarizer agent failed: {exc}") from exc

    answer = _extract_text_content(response.content)
    citations = _deduplicate_citations(findings)
    revision_count = state.get("revision_count", 0) + (1 if is_revision else 0)

    return {
        "draft_answer": answer,
        "citations": citations,
        "evaluation": None,  # Reset so Judge evaluates the new draft
        "revision_count": revision_count,
        **mgr.set_kv("citation_count", len(citations)),
        "execution_trace": [f"summarizer: generated report ({len(citations)} citation(s))"],
    }


def judge_node(state: ResearchGraphState) -> dict:
    """Judge agent evaluating report quality and completeness."""
    plan = state.get("plan")
    if plan is None:
        raise LLMInvocationError("Cannot run Judge without a ResearchPlan.")

    mgr = get_memory_manager()
    findings = mgr.select_evidence_context(state.get("findings", []))
    evaluation = evaluate_report(
        query=state["query"],
        answer=state.get("draft_answer", ""),
        plan=plan,
        findings=findings,
        analysis=state.get("analysis"),
    )
    return {
        "evaluation": evaluation,
        **mgr.set_kv_many(
            {
                "last_judge_score": evaluation.score,
                "last_judge_passed": evaluation.passed,
            }
        ),
        "execution_trace": [f"judge: passed={evaluation.passed}, score={evaluation.score:.2f}"],
    }


def memory_writer_node(
    state: ResearchGraphState,
    config: Optional[RunnableConfig] = None,
    store: Optional[BaseStore] = None,
) -> dict:
    """Promote final research summary from working memory into persistent user memory."""
    evaluation = state.get("evaluation")
    final_status = "completed" if (evaluation and evaluation.passed) else "completed_with_caveats"
    thread_id = ((config or {}).get("configurable") or {}).get("thread_id", "")

    mgr = get_memory_manager()
    promoted = mgr.promote_to_long_term(
        store,
        {**state, "status": final_status},
        thread_id=str(thread_id),
    )
    action = "saved memory" if promoted else "skipped persistent promotion"
    return {
        "status": final_status,
        **mgr.set_kv("memory_promoted", promoted),
        "execution_trace": [f"memory_writer: {action}, status={final_status}"],
    }
