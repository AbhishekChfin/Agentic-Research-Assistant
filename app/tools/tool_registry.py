"""Central registry mapping retrieval modes and tool names to LangChain tools."""

from __future__ import annotations

from collections.abc import Callable

from langchain_core.tools import BaseTool

from app.core.exceptions import ExternalToolError
from app.schemas.tool_schemas import Evidence, RetrievalMode
from app.tools.arxiv_tool import arxiv_search_tool, run_arxiv_search
from app.tools.rag_search import rag_search_tool, run_rag_search
from app.tools.web_search import run_web_search, web_search_tool
from app.tools.wikipedia_tool import run_wikipedia_search, wikipedia_search_tool

_MODE_RUNNERS: dict[RetrievalMode, Callable[..., list[Evidence]]] = {
    "web": run_web_search,
    "rag": run_rag_search,
    "arxiv": run_arxiv_search,
    "wikipedia": run_wikipedia_search,
}

_LANGCHAIN_TOOLS: dict[str, BaseTool] = {
    "web_search": web_search_tool,
    "rag_search": rag_search_tool,
    "arxiv_search": arxiv_search_tool,
    "wikipedia_search": wikipedia_search_tool,
}

_MODE_TO_TOOL_NAME: dict[RetrievalMode, str] = {
    "web": "web_search",
    "rag": "rag_search",
    "arxiv": "arxiv_search",
    "wikipedia": "wikipedia_search",
}


def get_all_langchain_tools() -> list[BaseTool]:
    """Return all registered LangChain tools for agent tool-binding."""
    return list(_LANGCHAIN_TOOLS.values())


def get_tool_for_mode(mode: RetrievalMode) -> BaseTool:
    """Return the LangChain tool corresponding to a retrieval mode."""
    tool_name = _MODE_TO_TOOL_NAME.get(mode)
    if not tool_name or tool_name not in _LANGCHAIN_TOOLS:
        raise ExternalToolError(f"Unsupported retrieval mode: {mode}")
    return _LANGCHAIN_TOOLS[tool_name]


def get_tool_by_name(name: str) -> BaseTool:
    """Look up a registered LangChain tool by name."""
    if name not in _LANGCHAIN_TOOLS:
        raise ExternalToolError(f"Unknown research tool: {name}")
    return _LANGCHAIN_TOOLS[name]


def execute_mode_search(
    mode: RetrievalMode,
    query: str,
    *,
    document_id: str | None = None,
    max_results: int = 3,
) -> list[Evidence]:
    """Execute the underlying search runner for a given retrieval mode."""
    runner = _MODE_RUNNERS.get(mode)
    if runner is None:
        raise ExternalToolError(f"Unsupported retrieval mode: {mode}")

    if mode == "rag":
        return runner(query=query, top_k=max_results, document_id=document_id)
    return runner(query=query, max_results=max_results)
