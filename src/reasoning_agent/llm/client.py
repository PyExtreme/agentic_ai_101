"""
LLM client wrapper for the ReAct agent.

This module provides a unified interface for LLM providers:
- Anthropic (Claude)
- OpenAI (GPT-4)

Design decisions:
1. Provider abstraction: Same interface regardless of backend
2. Retry with backoff: Handles rate limits gracefully
3. Token counting: Track usage for budgeting
4. Structured logging: Every call is observable
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from reasoning_agent.config.settings import Settings, get_settings
from reasoning_agent.utils.logging import get_logger
from reasoning_agent.utils.retry import RateLimitError, TransientError, with_retry

logger = get_logger(__name__)


@dataclass
class LLMResponse:
    """
    Standardized LLM response structure.

    Attributes:
        content: The generated text
        input_tokens: Tokens used for the prompt
        output_tokens: Tokens generated
        model: Model identifier used
        finish_reason: Why generation stopped
    """

    content: str
    input_tokens: int
    output_tokens: int
    model: str
    finish_reason: str = "stop"

    @property
    def total_tokens(self) -> int:
        """Total tokens used."""
        return self.input_tokens + self.output_tokens


class BaseLLMProvider(ABC):
    """Abstract base for LLM providers."""

    @abstractmethod
    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        """Generate completion."""
        ...


class AnthropicProvider(BaseLLMProvider):
    """Anthropic Claude provider."""

    def __init__(self, api_key: str, model: str):
        self.api_key = api_key
        self.model = model
        self._client: Any = None

    def _get_client(self) -> Any:
        """Lazy-load Anthropic client."""
        if self._client is None:
            try:
                from anthropic import Anthropic
            except ImportError:
                raise ImportError(
                    "anthropic package not installed. Install with: pip install anthropic"
                )
            self._client = Anthropic(api_key=self.api_key)
        return self._client

    @with_retry(max_attempts=3, retry_on=(RateLimitError, TransientError, ConnectionError))
    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        """Generate completion using Claude."""
        import asyncio

        client = self._get_client()

        # Run sync client in executor
        def do_complete() -> Any:
            try:
                return client.messages.create(
                    model=self.model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_prompt}],
                )
            except Exception as e:
                # Map to our error types
                error_str = str(e).lower()
                if "rate" in error_str or "429" in str(e):
                    raise RateLimitError(str(e)) from e
                if "timeout" in error_str or "connection" in error_str:
                    raise TransientError(str(e)) from e
                raise

        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(None, do_complete)

        return LLMResponse(
            content=response.content[0].text,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            model=response.model,
            finish_reason=response.stop_reason or "stop",
        )


class OpenAIProvider(BaseLLMProvider):
    """OpenAI GPT provider."""

    def __init__(self, api_key: str, model: str):
        self.api_key = api_key
        self.model = model
        self._client: Any = None

    def _get_client(self) -> Any:
        """Lazy-load OpenAI client."""
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError:
                raise ImportError(
                    "openai package not installed. Install with: pip install openai"
                )
            self._client = OpenAI(api_key=self.api_key)
        return self._client

    @with_retry(max_attempts=3, retry_on=(RateLimitError, TransientError, ConnectionError))
    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        """Generate completion using GPT."""
        import asyncio

        client = self._get_client()

        def do_complete() -> Any:
            try:
                return client.chat.completions.create(
                    model=self.model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )
            except Exception as e:
                error_str = str(e).lower()
                if "rate" in error_str or "429" in str(e):
                    raise RateLimitError(str(e)) from e
                if "timeout" in error_str or "connection" in error_str:
                    raise TransientError(str(e)) from e
                raise

        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(None, do_complete)

        choice = response.choices[0]
        return LLMResponse(
            content=choice.message.content or "",
            input_tokens=response.usage.prompt_tokens,
            output_tokens=response.usage.completion_tokens,
            model=response.model,
            finish_reason=choice.finish_reason or "stop",
        )


class LLMClient:
    """
    Unified LLM client with provider abstraction.

    Usage:
        client = LLMClient()  # Uses settings
        response = await client.complete(system_prompt, user_prompt)
    """

    def __init__(self, settings: Settings | None = None):
        """
        Initialize LLM client.

        Args:
            settings: Configuration settings. If None, loads from environment.
        """
        self.settings = settings or get_settings()
        self._provider: BaseLLMProvider | None = None

    def _get_provider(self) -> BaseLLMProvider:
        """Get or create the appropriate provider."""
        if self._provider is None:
            if self.settings.llm_provider == "anthropic":
                self._provider = AnthropicProvider(
                    api_key=self.settings.llm_api_key,
                    model=self.settings.llm_model,
                )
            elif self.settings.llm_provider == "openai":
                self._provider = OpenAIProvider(
                    api_key=self.settings.llm_api_key,
                    model=self.settings.llm_model,
                )
            else:
                raise ValueError(f"Unknown LLM provider: {self.settings.llm_provider}")
        return self._provider

    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """
        Generate an LLM completion.

        Args:
            system_prompt: System instructions
            user_prompt: User message/query
            temperature: Override default temperature
            max_tokens: Override default max tokens

        Returns:
            LLMResponse with generated content and metadata
        """
        provider = self._get_provider()

        temp = temperature if temperature is not None else self.settings.llm_temperature
        tokens = max_tokens if max_tokens is not None else self.settings.llm_max_tokens

        logger.debug(
            "llm_request",
            provider=self.settings.llm_provider,
            model=self.settings.llm_model,
            temperature=temp,
            max_tokens=tokens,
        )

        response = await provider.complete(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temp,
            max_tokens=tokens,
        )

        logger.info(
            "llm_response",
            model=response.model,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            finish_reason=response.finish_reason,
        )

        return response
