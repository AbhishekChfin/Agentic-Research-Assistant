"""Judge / Evaluator agent LLM client."""

from langchain_core.language_models.chat_models import BaseChatModel

from app.integrations.llm.base import get_llm_for_role


def get_judge_llm() -> BaseChatModel:
    """Return the dedicated LLM instance for the Judge agent."""
    return get_llm_for_role("judge")
