"""Wikipedia background knowledge search tool."""

from __future__ import annotations

import wikipedia
from langchain_core.tools import tool

from app.core.exceptions import ExternalToolError
from app.schemas.tool_schemas import Evidence, WikipediaSearchInput


def _truncate_summary(summary: str, max_chars: int = 600) -> str:
    cleaned = " ".join(summary.split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3] + "..."


def _fetch_page(title: str):
    try:
        return wikipedia.page(title, auto_suggest=False)
    except wikipedia.DisambiguationError as exc:
        if not exc.options:
            return None
        try:
            return wikipedia.page(exc.options[0], auto_suggest=False)
        except (wikipedia.DisambiguationError, wikipedia.PageError):
            return None
    except wikipedia.PageError:
        return None


def run_wikipedia_search(query: str, max_results: int = 3) -> list[Evidence]:
    """Search Wikipedia articles and return normalized Evidence items."""
    try:
        wikipedia.set_lang("en")
        titles = wikipedia.search(query, results=max_results)
    except Exception as exc:
        raise ExternalToolError(f"Wikipedia search failed: {exc}") from exc

    results: list[Evidence] = []
    seen_urls: set[str] = set()
    for title in titles:
        page = _fetch_page(title)
        if page is None or page.url in seen_urls:
            continue
        seen_urls.add(page.url)
        results.append(
            Evidence(
                claim=_truncate_summary(page.summary or ""),
                source_title=page.title,
                source_url=page.url,
                confidence=0.78,
                source_type="wikipedia",
                metadata={"pageid": getattr(page, "pageid", None)},
            )
        )
    return results


@tool("wikipedia_search", args_schema=WikipediaSearchInput)
def wikipedia_search_tool(query: str, max_results: int = 3) -> list[dict]:
    """Search Wikipedia for foundational concepts, definitions, history, and entity overviews."""
    return [ev.model_dump() for ev in run_wikipedia_search(query=query, max_results=max_results)]
