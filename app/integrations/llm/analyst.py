"""Analyst agent LLM client."""

from langchain_core.language_models.chat_models import BaseChatModel

from app.integrations.llm.base import get_llm_for_role


def get_analyst_llm() -> BaseChatModel:
    """Return the dedicated LLM instance for the Analyst agent."""
    return get_llm_for_role("analyst")
