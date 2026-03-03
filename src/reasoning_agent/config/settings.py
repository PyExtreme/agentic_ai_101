"""
Application settings with environment variable support.

This module uses pydantic-settings to provide type-safe configuration
that can be loaded from environment variables or .env files.

Design decisions:
1. All settings have sensible defaults where possible
2. Secrets (API keys) have no defaults and must be provided
3. Settings are cached via lru_cache for performance
4. Prefix "REACT_AGENT_" prevents collision with other env vars
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application configuration with environment variable support.

    Precedence (highest to lowest):
    1. Explicit values passed to constructor
    2. Environment variables
    3. .env file
    4. Default values

    All environment variables should be prefixed with REACT_AGENT_
    Example: REACT_AGENT_LLM_MODEL=claude-sonnet-4-20250514
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="REACT_AGENT_",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",  # Ignore unknown env vars
    )

    # -------------------------------------------------------------------------
    # LLM Configuration
    # -------------------------------------------------------------------------
    llm_provider: Literal["anthropic", "openai"] = Field(
        default="anthropic",
        description="LLM provider to use",
    )
    llm_model: str = Field(
        default="claude-sonnet-4-20250514",
        description="Model identifier for the LLM",
    )
    llm_api_key: str = Field(
        default="",  # Will be validated
        description="API key for the LLM provider",
    )
    llm_temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Temperature for LLM generation (0 = deterministic)",
    )
    llm_max_tokens: int = Field(
        default=4096,
        gt=0,
        description="Maximum tokens per LLM response",
    )

    # -------------------------------------------------------------------------
    # Tool Configuration
    # -------------------------------------------------------------------------
    tavily_api_key: str | None = Field(
        default=None,
        description="API key for Tavily web search",
    )
    use_duckduckgo_fallback: bool = Field(
        default=True,
        description="Use DuckDuckGo if Tavily unavailable",
    )

    # -------------------------------------------------------------------------
    # Agent Configuration
    # -------------------------------------------------------------------------
    max_iterations: int = Field(
        default=10,
        gt=0,
        le=50,
        description="Maximum reasoning iterations",
    )
    max_time_seconds: float = Field(
        default=120.0,
        gt=0,
        description="Maximum execution time in seconds",
    )
    max_tokens: int = Field(
        default=50000,
        gt=0,
        description="Maximum total tokens across all iterations",
    )

    # -------------------------------------------------------------------------
    # Logging Configuration
    # -------------------------------------------------------------------------
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(
        default="INFO",
        description="Logging level",
    )
    log_format: Literal["json", "console"] = Field(
        default="console",
        description="Log output format",
    )

    # -------------------------------------------------------------------------
    # Debug Configuration
    # -------------------------------------------------------------------------
    debug_mode: bool = Field(
        default=False,
        description="Enable verbose debug output",
    )
    save_traces: bool = Field(
        default=True,
        description="Save reasoning traces to files",
    )
    trace_output_dir: Path = Field(
        default=Path("./traces"),
        description="Directory for trace files",
    )

    @field_validator("llm_api_key")
    @classmethod
    def validate_api_key(cls, v: str) -> str:
        """Warn if API key is not set (allow empty for testing)."""
        if not v:
            import warnings

            warnings.warn(
                "LLM API key not set. Set REACT_AGENT_LLM_API_KEY environment variable.",
                UserWarning,
                stacklevel=2,
            )
        return v

    @field_validator("trace_output_dir")
    @classmethod
    def ensure_trace_dir_exists(cls, v: Path) -> Path:
        """Create trace directory if it doesn't exist."""
        v.mkdir(parents=True, exist_ok=True)
        return v


@lru_cache
def get_settings() -> Settings:
    """
    Get cached settings singleton.

    Using lru_cache ensures settings are only loaded once,
    improving performance and ensuring consistency.

    To force reload (e.g., in tests):
        get_settings.cache_clear()
    """
    return Settings()
