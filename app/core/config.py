"""
app/core/config.py — All configuration via pydantic-settings.
Every setting reads from environment variables (or .env file).
NEVER hardcode secrets.
"""
from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── LLM Providers ─────────────────────────────────────────────────────────
    groq_api_key: str = Field(..., description="Groq API key (free tier)")
    gemini_api_key: str = Field(..., description="Gemini API key (free tier fallback)")
    llm_provider: Literal["groq", "gemini"] = Field(
        default="groq",
        description="Primary LLM provider. Groq is default (free, fast).",
    )

    # Groq model for all agents — supports function calling + JSON mode
    groq_model: str = Field(
        default="llama-3.3-70b-versatile",
        description="Groq model to use for all agents",
    )
    # Gemini fallback model
    gemini_model: str = Field(
        default="gemini/gemini-1.5-flash",
        description="Gemini model (LiteLLM format) for fallback",
    )

    # ── Embeddings ────────────────────────────────────────────────────────────
    embedding_api_key: str = Field(
        ..., description="Jina AI embedding API key (free, no credit card)"
    )
    embedding_model: str = Field(
        default="jina-embeddings-v3",
        description="Jina embedding model name",
    )
    embedding_api_url: str = Field(
        default="https://api.jina.ai/v1/embeddings",
        description="Jina embeddings endpoint",
    )

    # ── GitHub (memory snapshots + GitHub MCP) ────────────────────────────────
    github_pat: str = Field(
        ..., description="GitHub Personal Access Token with repo scope"
    )
    github_repo: str = Field(
        default="your-username/digitalSofts-ai-memory",
        description="GitHub repo for memory snapshots (owner/repo format)",
    )
    github_api_url: str = Field(
        default="https://api.github.com",
        description="GitHub API base URL",
    )

    # ── Memory / Chroma ───────────────────────────────────────────────────────
    # If set → use mounted disk (paid Render tier or local dev with a real dir).
    # If NOT set → use GitHub snapshot strategy (default, zero-cost).
    chroma_persist_dir: str | None = Field(
        default=None,
        description=(
            "Absolute path for Chroma persistent storage. "
            "If not set, snapshots are committed to GitHub."
        ),
    )
    chroma_local_dir: str = Field(
        default="chroma_data",
        description="Local (ephemeral) Chroma directory when no persist dir is set",
    )

    # ── App settings ──────────────────────────────────────────────────────────
    environment: Literal["development", "staging", "production"] = Field(
        default="development"
    )
    rate_limit_per_minute: int = Field(
        default=20, description="Max requests per minute per IP to POST /projects/run"
    )

    # Workspace directory for the filesystem MCP server (scoped, path-traversal safe)
    workspace_dir: str = Field(
        default="workspace",
        description="Relative path for the MCP filesystem server root",
    )

    # ── Agent supervision ─────────────────────────────────────────────────────
    supervisor_max_restarts: int = Field(
        default=3,
        description="Max agent restarts within the rolling window before marking down",
    )
    supervisor_window_seconds: int = Field(
        default=300,  # 5 minutes
        description="Rolling window (seconds) for restart counting",
    )

    # ── OpenAI Agents SDK ─────────────────────────────────────────────────────
    # Disable built-in tracing — we're not on the OpenAI platform
    openai_agents_disable_tracing: bool = Field(
        default=True,
        alias="OPENAI_AGENTS_DISABLE_TRACING",
    )

    # ── A2A agent ports ───────────────────────────────────────────────────────
    # Binding on 127.0.0.1 only — never exposed outside the container
    agent_host: str = Field(default="127.0.0.1")
    ceo_port: int = Field(default=9001)
    cto_port: int = Field(default=9002)
    pm_port: int = Field(default=9003)
    engineer_port: int = Field(default=9004)
    reviewer_port: int = Field(default=9005)
    devops_port: int = Field(default=9006)
    qa_port: int = Field(default=9007)
    marketing_port: int = Field(default=9008)
    research_port: int = Field(default=9009)


# Singleton — import this everywhere
settings = Settings()  # type: ignore[call-arg]
