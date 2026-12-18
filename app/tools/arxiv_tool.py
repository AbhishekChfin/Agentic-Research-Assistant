"""arXiv academic paper search tool."""

from __future__ import annotations

import arxiv
from langchain_core.tools import tool

from app.core.exceptions import ExternalToolError
from app.schemas.tool_schemas import ArxivSearchInput, Evidence


def _format_abstract(summary: str, max_chars: int = 600) -> str:
    cleaned = " ".join(summary.split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3] + "..."


def run_arxiv_search(query: str, max_results: int = 3) -> list[Evidence]:
    """Search arXiv papers by relevance and return normalized Evidence items."""
    try:
        client = arxiv.Client(page_size=max_results, delay_seconds=1.0, num_retries=2)
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance,
        )
        papers = list(client.results(search))
    except Exception as exc:
        raise ExternalToolError(f"arXiv search failed: {exc}") from exc

    results: list[Evidence] = []
    for paper in papers:
        authors = ", ".join(a.name for a in (paper.authors or [])[:4])
        published = paper.published.strftime("%Y-%m-%d") if paper.published else "unknown"
        abstract = _format_abstract(paper.summary or "")
        claim = f"{paper.title} ({published}; Authors: {authors or 'N/A'}). {abstract}"
        results.append(
            Evidence(
                claim=claim,
                source_title=paper.title,
                source_url=paper.entry_id or "",
                confidence=0.85,
                source_type="arxiv",
                metadata={
                    "authors": [a.name for a in (paper.authors or [])],
                    "published": published,
                    "primary_category": getattr(paper, "primary_category", None),
                    "pdf_url": getattr(paper, "pdf_url", None),
                },
            )
        )
    return results


@tool("arxiv_search", args_schema=ArxivSearchInput)
def arxiv_search_tool(query: str, max_results: int = 3) -> list[dict]:
    """Search arXiv preprints and academic papers for scientific and ML research."""
    return [ev.model_dump() for ev in run_arxiv_search(query=query, max_results=max_results)]
