"""
Web search tool for retrieving current information.

This tool provides web search capability using:
1. Tavily API (preferred - designed for AI agents)
2. DuckDuckGo (fallback - no API key required)

Design decisions:
- Tavily preferred because it returns AI-optimized summaries
- DuckDuckGo as fallback ensures the tool always works
- Results are formatted consistently regardless of backend
- Rate limiting and retry handled at tool level
"""

from typing import Any

from pydantic import Field

from reasoning_agent.config.settings import get_settings
from reasoning_agent.tools.base import BaseTool, ToolInput, ToolOutput
from reasoning_agent.utils.logging import get_logger

logger = get_logger(__name__)


class WebSearchInput(ToolInput):
    """
    Input schema for web search tool.

    Attributes:
        query: The search query string
        max_results: Maximum number of results to return
        search_depth: How thorough the search should be
    """

    query: str = Field(
        description="The search query. Be specific for better results.",
        min_length=1,
        max_length=500,
    )
    max_results: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Maximum number of search results to return",
    )
    search_depth: str = Field(
        default="basic",
        description="Search depth: 'basic' for quick results, 'advanced' for comprehensive",
    )


class SearchResult(ToolInput):
    """Single search result structure."""

    title: str
    url: str
    snippet: str
    score: float = 0.0


class WebSearchTool(BaseTool[WebSearchInput]):
    """
    Web search tool for retrieving current information.

    Use this tool when you need:
    - Current events or news
    - Information that may have changed since training
    - Verification of facts
    - Research on specific topics

    The tool will automatically use the best available search backend.

    Example usage by LLM:
        Action: {"tool": "web_search", "parameters": {"query": "NVIDIA stock news today"}}
    """

    @property
    def name(self) -> str:
        return "web_search"

    @property
    def description(self) -> str:
        return (
            "Search the web for current information. Use this when you need "
            "real-time data, recent news, or information that may not be in "
            "your training data. Returns a list of relevant search results "
            "with titles, URLs, and content snippets."
        )

    @property
    def input_schema(self) -> type[WebSearchInput]:
        return WebSearchInput

    async def execute(self, input_data: WebSearchInput) -> ToolOutput:
        """
        Execute web search.

        Tries Tavily first, falls back to DuckDuckGo.
        """
        settings = get_settings()

        # Try Tavily if configured
        if settings.tavily_api_key:
            try:
                return await self._search_tavily(input_data, settings.tavily_api_key)
            except Exception as e:
                logger.warning("tavily_search_failed", error=str(e))
                if not settings.use_duckduckgo_fallback:
                    return ToolOutput(
                        success=False,
                        error=f"Tavily search failed: {str(e)}",
                    )

        # Fallback to DuckDuckGo
        if settings.use_duckduckgo_fallback or not settings.tavily_api_key:
            try:
                return await self._search_duckduckgo(input_data)
            except Exception as e:
                logger.error("duckduckgo_search_failed", error=str(e))
                return ToolOutput(
                    success=False,
                    error=f"Search failed: {str(e)}",
                )

        return ToolOutput(
            success=False,
            error="No search backend available. Configure TAVILY_API_KEY or enable DuckDuckGo fallback.",
        )

    async def _search_tavily(
        self, input_data: WebSearchInput, api_key: str
    ) -> ToolOutput:
        """
        Search using Tavily API.

        Tavily is designed for AI agents and returns:
        - AI-optimized summaries
        - Relevance scores
        - Clean content extraction
        """
        try:
            from tavily import TavilyClient
        except ImportError:
            raise ImportError(
                "Tavily package not installed. Install with: pip install tavily-python"
            )

        client = TavilyClient(api_key=api_key)

        # Map search depth
        search_depth = "advanced" if input_data.search_depth == "advanced" else "basic"

        response = client.search(
            query=input_data.query,
            max_results=input_data.max_results,
            search_depth=search_depth,
        )

        results = []
        for item in response.get("results", []):
            results.append(
                {
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "snippet": item.get("content", "")[:500],  # Truncate long content
                    "score": item.get("score", 0.0),
                }
            )

        return ToolOutput(
            success=True,
            data={
                "query": input_data.query,
                "results": results,
                "answer": response.get("answer"),  # Tavily's AI summary
            },
            metadata={
                "backend": "tavily",
                "result_count": len(results),
            },
        )

    async def _search_duckduckgo(self, input_data: WebSearchInput) -> ToolOutput:
        """
        Search using DuckDuckGo.

        DuckDuckGo requires no API key and provides decent results.
        Uses the duckduckgo-search library.
        """
        try:
            from duckduckgo_search import DDGS
        except ImportError:
            raise ImportError(
                "DuckDuckGo search package not installed. "
                "Install with: pip install duckduckgo-search"
            )

        # Run in executor to avoid blocking (DDGS is sync)
        import asyncio

        def do_search() -> list[dict[str, Any]]:
            with DDGS() as ddgs:
                results = list(
                    ddgs.text(
                        input_data.query,
                        max_results=input_data.max_results,
                    )
                )
            return results

        loop = asyncio.get_event_loop()
        raw_results = await loop.run_in_executor(None, do_search)

        results = []
        for item in raw_results:
            results.append(
                {
                    "title": item.get("title", ""),
                    "url": item.get("href", ""),
                    "snippet": item.get("body", "")[:500],
                    "score": 0.0,  # DuckDuckGo doesn't provide scores
                }
            )

        return ToolOutput(
            success=True,
            data={
                "query": input_data.query,
                "results": results,
            },
            metadata={
                "backend": "duckduckgo",
                "result_count": len(results),
            },
        )
