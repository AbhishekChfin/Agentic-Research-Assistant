"""Application configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["groq", "google_genai"]
AgentRole = Literal["planner", "researcher", "analyst", "summarizer", "judge"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class LLMRoleConfig(BaseModel):
    """Per-agent LLM provider and generation parameters."""

    provider: LLMProvider
    model: str
    temperature: float = 0.0
    max_tokens: int | None = None
    max_retries: int = 2


class Settings(BaseSettings):
    """Centralized runtime settings loaded from environment / .env."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    APP_NAME: str = "Agentic Research Assistant"
    APP_ENV: Literal["development", "test", "production"] = "development"
    APP_VERSION: str = "0.2.0"
    LOG_LEVEL: str = "INFO"
    LOG_JSON: bool = False

    # API Keys (never hardcoded; must come from environment or .env)
    GOOGLE_API_KEY: SecretStr | None = None
    GROQ_API_KEY: SecretStr | None = None
    TAVILY_API_KEY: SecretStr | None = None

    # Per-role LLM defaults (matches user-confirmed split)
    PLANNER_PROVIDER: LLMProvider = "groq"
    PLANNER_LLM: str = "qwen/qwen3.8-27b"
    PLANNER_TEMPERATURE: float = 0.0
    PLANNER_MAX_TOKENS: int | None = 1500

    # Researcher
    RESEARCHER_PROVIDER: LLMProvider = "groq"
    RESEARCHER_LLM: str = "qwen/qwen3.8-27b"
    RESEARCHER_TEMPERATURE: float = 0.0
    RESEARCHER_MAX_TOKENS: int | None = 2000

    # Analyst
    ANALYST_PROVIDER: LLMProvider = "groq"
    ANALYST_LLM: str = "qwen/qwen3.8-27b"
    ANALYST_TEMPERATURE: float = 0.0
    ANALYST_MAX_TOKENS: int | None = 2000

    # Summarizer
    SUMMARIZER_PROVIDER: LLMProvider = "google_genai"
    SUMMARIZER_LLM: str = "gemini-2.5-flash"
    SUMMARIZER_TEMPERATURE: float = 0.2
    SUMMARIZER_MAX_TOKENS: int | None = 4096

    # Judge
    JUDGE_PROVIDER: LLMProvider = "google_genai"
    JUDGE_LLM: str = "gemini-3.8-flash"
    JUDGE_TEMPERATURE: float = 0.0
    JUDGE_MAX_TOKENS: int | None = 1500

    LLM_MAX_RETRIES: int = 2

    # PostgreSQL
    POSTGRES_USER: str = "research_user"
    POSTGRES_PASSWORD: str = "research_pass"
    POSTGRES_DB: str = "research_assistant"
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5433
    DATABASE_URL: str | None = None
    DB_ECHO: bool = False

    # Qdrant Vector Store
    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    QDRANT_URL: str | None = None
    QDRANT_API_KEY: SecretStr | None = None
    QDRANT_COLLECTION_NAME: str = "research_documents"

    # Memory Management
    MAX_WORKING_FINDINGS: int = 25
    MAX_USER_MEMORIES: int = 10
    MIN_MEMORY_SAVE_SCORE: float = 0.6

    # Embeddings, Document Processing & Local Storage
    EMBEDDING_MODEL: str = "BAAI/bge-base-en-v1.5"
    EMBEDDING_DIM: int = 768
    MAX_PDF_FILE_SIZE_MB: int = 25
    DIRECT_CONTEXT_TOKEN_THRESHOLD: int = 4_000
    MAX_DOCUMENT_TOKENS: int = 100_000
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 120
    ENABLE_FAISS_INDEX: bool = False
    DATA_DIR: Path = Field(default=PROJECT_ROOT / "data")
    PDF_UPLOAD_DIR: Path = Field(default=PROJECT_ROOT / "data" / "docs")
    FAISS_INDEX_DIR: Path = Field(default=PROJECT_ROOT / "data" / "processed" / "faiss")

    @property
    def sqlalchemy_database_url(self) -> str:
        """Return the SQLAlchemy psycopg3 connection URI."""
        if self.DATABASE_URL:
            return self.DATABASE_URL
        return (
            f"postgresql+psycopg://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )

    @property
    def psycopg_database_url(self) -> str:
        """Return a standard libpq/psycopg URI for LangGraph Postgres checkpointer/store."""
        raw = self.sqlalchemy_database_url
        return raw.replace("postgresql+psycopg://", "postgresql://", 1)

    def get_llm_role_config(self, role: AgentRole) -> LLMRoleConfig:
        """Return the resolved LLM configuration for a given agent role."""
        role_map: dict[AgentRole, LLMRoleConfig] = {
            "planner": LLMRoleConfig(
                provider=self.PLANNER_PROVIDER,
                model=self.PLANNER_LLM,
                temperature=self.PLANNER_TEMPERATURE,
                max_tokens=self.PLANNER_MAX_TOKENS,
                max_retries=self.LLM_MAX_RETRIES,
            ),
            "researcher": LLMRoleConfig(
                provider=self.RESEARCHER_PROVIDER,
                model=self.RESEARCHER_LLM,
                temperature=self.RESEARCHER_TEMPERATURE,
                max_tokens=self.RESEARCHER_MAX_TOKENS,
                max_retries=self.LLM_MAX_RETRIES,
            ),
            "analyst": LLMRoleConfig(
                provider=self.ANALYST_PROVIDER,
                model=self.ANALYST_LLM,
                temperature=self.ANALYST_TEMPERATURE,
                max_tokens=self.ANALYST_MAX_TOKENS,
                max_retries=self.LLM_MAX_RETRIES,
            ),
            "summarizer": LLMRoleConfig(
                provider=self.SUMMARIZER_PROVIDER,
                model=self.SUMMARIZER_LLM,
                temperature=self.SUMMARIZER_TEMPERATURE,
                max_tokens=self.SUMMARIZER_MAX_TOKENS,
                max_retries=self.LLM_MAX_RETRIES,
            ),
            "judge": LLMRoleConfig(
                provider=self.JUDGE_PROVIDER,
                model=self.JUDGE_LLM,
                temperature=self.JUDGE_TEMPERATURE,
                max_tokens=self.JUDGE_MAX_TOKENS,
                max_retries=self.LLM_MAX_RETRIES,
            ),
        }
        return role_map[role]


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
