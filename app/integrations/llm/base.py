"""Shared LangChain chat model factory parameterized by agent role."""

from __future__ import annotations

from functools import lru_cache

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from app.core.config import AgentRole, LLMRoleConfig, Settings, get_settings
from app.core.exceptions import ConfigurationError


def build_chat_model(
    role: AgentRole,
    role_config: LLMRoleConfig,
    settings: Settings,
) -> BaseChatModel:
    """Instantiate a LangChain chat model for a specific agent role."""
    if role_config.provider == "groq":
        if not settings.GROQ_API_KEY:
            raise ConfigurationError(
                f"GROQ_API_KEY is required for '{role}' agent using model '{role_config.model}'."
            )
        return ChatGroq(
            model=role_config.model,
            groq_api_key=settings.GROQ_API_KEY.get_secret_value(),
            temperature=role_config.temperature,
            max_tokens=role_config.max_tokens,
            max_retries=role_config.max_retries,
        )

    if role_config.provider == "google_genai":
        if not settings.GOOGLE_API_KEY:
            raise ConfigurationError(
                f"GOOGLE_API_KEY is required for '{role}' agent using model '{role_config.model}'."
            )
        kwargs: dict = {
            "model": role_config.model,
            "google_api_key": settings.GOOGLE_API_KEY.get_secret_value(),
            "temperature": role_config.temperature,
            "max_retries": role_config.max_retries,
        }
        if role_config.max_tokens is not None:
            kwargs["max_output_tokens"] = role_config.max_tokens
        return ChatGoogleGenerativeAI(**kwargs)

    raise ConfigurationError(f"Unsupported LLM provider '{role_config.provider}' for role '{role}'.")


@lru_cache(maxsize=8)
def get_llm_for_role(role: AgentRole) -> BaseChatModel:
    """Return a cached, role-specific LLM instance."""
    settings = get_settings()
    role_config = settings.get_llm_role_config(role)
    return build_chat_model(role=role, role_config=role_config, settings=settings)


def clear_llm_cache() -> None:
    """Clear cached LLM instances (useful in tests)."""
    get_llm_for_role.cache_clear()
