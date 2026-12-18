"""Tavily web search tool for real-time public information retrieval."""

from __future__ import annotations

import requests
from langchain_core.tools import tool
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.core.config import get_settings
from app.core.exceptions import ExternalToolError
from app.schemas.tool_schemas import Evidence, WebSearchInput

TAVILY_SEARCH_URL = "https://api.tavily.com/search"


@retry(
    retry=retry_if_exception_type(requests.RequestException),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.5, min=0.5, max=4),
    reraise=True,
)
def _post_tavily(api_key: str, query: str, max_results: int) -> dict:
    response = requests.post(
        TAVILY_SEARCH_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "query": query,
            "search_depth": "basic",
            "max_results": max_results,
            "include_answer": False,
            "include_raw_content": False,
        },
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def run_web_search(query: str, max_results: int = 3) -> list[Evidence]:
    """Search the web via Tavily and return normalized Evidence objects."""
    settings = get_settings()
    if not settings.TAVILY_API_KEY:
        raise ExternalToolError("TAVILY_API_KEY is not configured for web_search.")

    try:
        payload = _post_tavily(settings.TAVILY_API_KEY.get_secret_value(), query, max_results)
    except requests.RequestException as exc:
        raise ExternalToolError(f"Tavily web search failed: {exc}") from exc

    results = payload.get("results", [])
    evidence_list: list[Evidence] = []
    for item in results:
        score = float(item.get("score", 0.7))
        evidence_list.append(
            Evidence(
                claim=(item.get("content") or "No content returned.").strip(),
                source_title=(item.get("title") or "Untitled web source").strip(),
                source_url=item.get("url") or "",
                confidence=max(0.0, min(1.0, score)),
                source_type="web",
            )
        )
    return evidence_list


@tool("web_search", args_schema=WebSearchInput)
def web_search_tool(query: str, max_results: int = 3) -> list[dict]:
    """Search the live web for recent facts, documentation, news, and external references."""
    return [ev.model_dump() for ev in run_web_search(query=query, max_results=max_results)]
