"""Simple Streamlit frontend for the Agentic Research Assistant."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.frontend.api_client import ApiClientError, ResearchApiClient

TERMINAL_STATUSES = {"completed", "completed_with_caveats", "failed"}


def _get_client(api_url: str) -> ResearchApiClient:
    return ResearchApiClient(base_url=api_url)


def render_sidebar(api_url: str) -> tuple[ResearchApiClient, str, str | None]:
    """Render connection controls, user ID, PDF upload, and document selector."""
    with st.sidebar:
        st.header("Settings & Documents")
        configured_url = st.text_input("FastAPI URL", value=api_url)
        client = _get_client(configured_url)
        user_id = st.text_input("User ID (Memory Scope)", value="default").strip() or "default"

        try:
            health = client.health()
            st.caption(f"Backend: `{health.get('status', 'unknown')}`")
        except ApiClientError as exc:
            st.error(f"Backend unreachable: {exc}")

        st.divider()
        st.subheader("Upload PDF (PyMuPDF + Token Routing)")
        uploaded = st.file_uploader("Choose a PDF file", type=["pdf"])
        if uploaded is not None and st.button("Upload & Process PDF", use_container_width=True):
            with st.spinner("Extracting and checking token threshold..."):
                try:
                    res = client.upload_pdf(uploaded.name, uploaded.getvalue())
                    if res.get("status") == "direct":
                        st.success(
                            f"Direct Context `{res['filename']}` "
                            f"({res['page_count']} pages, {res['token_count']} tokens; skipped RAG)"
                        )
                    else:
                        st.success(
                            f"Indexed `{res['filename']}` in Qdrant "
                            f"({res['page_count']} pages, {res['token_count']} tokens, {res['chunk_count']} chunks)"
                        )
                    st.session_state["selected_doc_id"] = res["document_id"]
                except ApiClientError as exc:
                    st.error(str(exc))

        docs: list[dict[str, Any]] = []
        try:
            docs = client.list_documents(limit=25)
        except ApiClientError:
            pass

        doc_options: dict[str, str | None] = {"All / None selected": None}
        for doc in docs:
            doc_status = doc.get("status")
            if doc_status == "direct":
                label = f"{doc['filename']} (direct: {doc['token_count']} tokens)"
                doc_options[label] = doc["id"]
            elif doc_status == "indexed":
                label = f"{doc['filename']} (RAG: {doc['chunk_count']} chunks)"
                doc_options[label] = doc["id"]

        chosen_label = st.selectbox("Attach Document to Query", options=list(doc_options.keys()))
        return client, user_id, doc_options[chosen_label]


def render_task_result(client: ResearchApiClient, detail: dict[str, Any], user_id: str) -> None:
    """Render agent execution status, plan, report, evaluation, and citations."""
    status = detail.get("status", "unknown")
    phase = detail.get("current_phase", "unknown")
    score = detail.get("evaluation_score")

    col1, col2, col3 = st.columns(3)
    col1.metric("Status", status)
    col2.metric("Current Phase", phase)
    col3.metric("Judge Score", f"{score:.2f}" if isinstance(score, (int, float)) else "N/A")

    if detail.get("error_message"):
        st.error(detail["error_message"])

    with st.expander("Agent Execution Status & Logs", expanded=(status not in TERMINAL_STATUSES)):
        logs = detail.get("logs") or []
        if not logs:
            st.caption("Waiting for agent logs...")
        for log in logs:
            st.write(f"- **{log['step_name']}** (`{log['status']}`): {log['detail']}")

    if detail.get("plan"):
        with st.expander("Research Plan"):
            for sub in detail["plan"].get("subtasks", []):
                st.write(f"- **{sub['id']}** [`{sub['mode']}`]: {sub['task']}")

    if detail.get("analysis"):
        with st.expander("Analyst Insights"):
            analysis = detail["analysis"]
            for insight in analysis.get("key_insights", []):
                st.write(f"- {insight}")
            gaps = analysis.get("contradictions_or_gaps") or []
            if gaps:
                st.caption("Gaps / Notes: " + "; ".join(gaps))

    if detail.get("report_text"):
        st.subheader("Research Report")
        st.markdown(detail["report_text"])

        if st.button("Save Report", key=f"save_{detail['task_id']}"):
            try:
                saved = client.save_report(task_id=detail["task_id"], user_id=user_id)
                st.success(f"Saved report `{saved['title']}`.")
            except ApiClientError as exc:
                st.error(str(exc))

    citations = detail.get("citations") or []
    if citations:
        st.subheader("Source Citations")
        for idx, cite in enumerate(citations, start=1):
            source_type = cite.get("source_type") or "source"
            title = cite.get("title") or "Untitled"
            url = cite.get("url") or ""
            if url.startswith("http"):
                st.write(f"{idx}. [{title}]({url}) (`{source_type}`)")
            else:
                st.write(f"{idx}. {title} (`{source_type}`) {url}")


def render_research_tab(client: ResearchApiClient, user_id: str, selected_doc_id: str | None) -> None:
    """Render the main research query & pasted-text interface with live polling."""
    st.subheader("Ask a Research Question")
    query = st.text_area(
        "Topic or Research Query",
        placeholder="e.g., Compare state space models and Transformers on long-context reasoning",
        height=90,
    )
    pasted_text = st.text_area(
        "Optional Pasted / Written Context Text",
        placeholder="Paste notes, article excerpts, or text you want included in RAG retrieval...",
        height=120,
    )
    pasted_title = st.text_input("Context Title (if pasting text)", value="Pasted Research Context")

    if st.button("Start Research", type="primary"):
        if not query.strip():
            st.warning("Please enter a research query.")
        else:
            try:
                created = client.start_research(
                    query=query.strip(),
                    user_id=user_id,
                    document_id=selected_doc_id,
                    pasted_text=pasted_text.strip() or None,
                    pasted_text_title=pasted_title.strip() or "Pasted Research Context",
                )
                st.session_state["active_task_id"] = created["task_id"]
            except ApiClientError as exc:
                st.error(str(exc))

    active_task_id = st.session_state.get("active_task_id")
    if not active_task_id:
        return

    placeholder = st.empty()
    while True:
        try:
            detail = client.get_task_detail(active_task_id)
        except ApiClientError as exc:
            st.error(str(exc))
            break

        with placeholder.container():
            render_task_result(client, detail, user_id)

        if detail.get("status") in TERMINAL_STATUSES:
            break
        time.sleep(1.0)


def render_history_tab(client: ResearchApiClient, user_id: str) -> None:
    """Render past research runs for the active user."""
    st.subheader("Research History")
    try:
        history = client.list_history(user_id=user_id)
    except ApiClientError as exc:
        st.error(str(exc))
        return

    if not history:
        st.info("No research runs recorded yet.")
        return

    for item in history:
        score = item.get("evaluation_score")
        score_str = f" | score={score:.2f}" if isinstance(score, (int, float)) else ""
        with st.container(border=True):
            st.write(f"**{item['query']}**")
            st.caption(f"Task `{item['task_id']}` | `{item['status']}`{score_str}")
            if st.button("View Result", key=f"view_{item['task_id']}"):
                st.session_state["active_task_id"] = item["task_id"]
                st.info("Loaded into the Research tab.")


def render_saved_reports_tab(client: ResearchApiClient, user_id: str) -> None:
    """Render saved research reports with delete capability."""
    st.subheader("Saved Reports")
    try:
        reports = client.list_saved_reports(user_id=user_id)
    except ApiClientError as exc:
        st.error(str(exc))
        return

    if not reports:
        st.info("No saved reports yet.")
        return

    for report in reports:
        with st.expander(f"{report['title']} (score: {report.get('evaluation_score') or 'N/A'})"):
            st.caption(f"Query: {report['query']}")
            st.markdown(report["report_markdown"])
            if st.button("Delete Report", key=f"del_{report['id']}"):
                try:
                    client.delete_saved_report(report["id"])
                    st.rerun()
                except ApiClientError as exc:
                    st.error(str(exc))


def main() -> None:
    st.set_page_config(page_title="Agentic Research Assistant", layout="wide")
    st.title("Agentic Research Assistant")

    default_url = os.getenv("RESEARCH_API_URL", "http://127.0.0.1:8000")
    client, user_id, selected_doc_id = render_sidebar(default_url)

    tab_research, tab_history, tab_reports = st.tabs(["Research", "History", "Saved Reports"])
    with tab_research:
        render_research_tab(client, user_id, selected_doc_id)
    with tab_history:
        render_history_tab(client, user_id)
    with tab_reports:
        render_saved_reports_tab(client, user_id)


if __name__ == "__main__":
    main()
