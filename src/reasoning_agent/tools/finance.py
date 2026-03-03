"""
Finance data tool for retrieving stock and market information.

This tool uses yfinance to fetch:
- Current stock prices
- Historical data
- 52-week highs/lows
- Company information
- Key financial metrics

Design decisions:
- yfinance is free and doesn't require API keys
- Results include metadata about data freshness
- Multiple metrics can be requested in one call
- Graceful handling of invalid tickers
"""

from datetime import datetime
from typing import Any, Literal

from pydantic import Field, field_validator

from reasoning_agent.tools.base import BaseTool, ToolInput, ToolOutput
from reasoning_agent.utils.logging import get_logger

logger = get_logger(__name__)


# Valid metrics that can be requested
MetricType = Literal[
    "current_price",
    "previous_close",
    "open",
    "day_high",
    "day_low",
    "52_week_high",
    "52_week_low",
    "volume",
    "market_cap",
    "pe_ratio",
    "dividend_yield",
    "beta",
    "company_info",
]


class FinanceInput(ToolInput):
    """
    Input schema for finance data tool.

    Attributes:
        ticker: Stock ticker symbol (e.g., "NVDA", "AAPL")
        metrics: List of metrics to retrieve
    """

    ticker: str = Field(
        description="Stock ticker symbol (e.g., 'NVDA' for Nvidia, 'AAPL' for Apple)",
        min_length=1,
        max_length=10,
    )
    metrics: list[MetricType] = Field(
        default=["current_price", "previous_close", "52_week_high", "52_week_low"],
        description=(
            "Metrics to retrieve. Options: current_price, previous_close, open, "
            "day_high, day_low, 52_week_high, 52_week_low, volume, market_cap, "
            "pe_ratio, dividend_yield, beta, company_info"
        ),
    )

    @field_validator("ticker")
    @classmethod
    def normalize_ticker(cls, v: str) -> str:
        """Normalize ticker to uppercase."""
        return v.upper().strip()


class FinanceTool(BaseTool[FinanceInput]):
    """
    Finance data tool for stock market information.

    Use this tool when you need:
    - Current stock prices
    - Historical price data (52-week high/low)
    - Company financial metrics
    - Market data

    The tool fetches real-time data from Yahoo Finance.

    Example usage by LLM:
        Action: {
            "tool": "finance_data",
            "parameters": {
                "ticker": "NVDA",
                "metrics": ["current_price", "52_week_high", "52_week_low"]
            }
        }
    """

    @property
    def name(self) -> str:
        return "finance_data"

    @property
    def description(self) -> str:
        return (
            "Retrieve financial data for stocks. Use this when you need current "
            "stock prices, 52-week highs/lows, market cap, or other financial metrics. "
            "Provide a ticker symbol (e.g., 'NVDA' for Nvidia) and specify which "
            "metrics you need."
        )

    @property
    def input_schema(self) -> type[FinanceInput]:
        return FinanceInput

    async def execute(self, input_data: FinanceInput) -> ToolOutput:
        """
        Fetch financial data for the specified ticker.
        """
        try:
            import yfinance as yf
        except ImportError:
            return ToolOutput(
                success=False,
                error="yfinance package not installed. Install with: pip install yfinance",
            )

        try:
            # Run in executor to avoid blocking (yfinance is sync)
            import asyncio

            loop = asyncio.get_event_loop()
            data = await loop.run_in_executor(
                None, self._fetch_data, input_data.ticker, input_data.metrics
            )

            return ToolOutput(
                success=True,
                data=data,
                metadata={
                    "ticker": input_data.ticker,
                    "metrics_requested": input_data.metrics,
                    "fetch_time": datetime.now().isoformat(),
                },
            )

        except Exception as e:
            logger.error("finance_fetch_failed", ticker=input_data.ticker, error=str(e))
            return ToolOutput(
                success=False,
                error=f"Failed to fetch data for {input_data.ticker}: {str(e)}",
            )

    def _fetch_data(self, ticker: str, metrics: list[str]) -> dict[str, Any]:
        """
        Synchronous data fetch using yfinance.

        Maps requested metrics to yfinance data fields.
        """
        import yfinance as yf

        stock = yf.Ticker(ticker)
        info = stock.info

        # Check if ticker is valid
        if not info or info.get("regularMarketPrice") is None:
            # Try to get basic info anyway
            if info.get("shortName") is None:
                raise ValueError(f"Invalid ticker symbol: {ticker}")

        result: dict[str, Any] = {
            "ticker": ticker,
            "name": info.get("shortName") or info.get("longName", ticker),
            "currency": info.get("currency", "USD"),
        }

        # Map metrics to yfinance fields
        metric_mapping = {
            "current_price": (
                "regularMarketPrice",
                "currentPrice",
                "previousClose",
            ),
            "previous_close": ("previousClose", "regularMarketPreviousClose"),
            "open": ("regularMarketOpen", "open"),
            "day_high": ("regularMarketDayHigh", "dayHigh"),
            "day_low": ("regularMarketDayLow", "dayLow"),
            "52_week_high": ("fiftyTwoWeekHigh",),
            "52_week_low": ("fiftyTwoWeekLow",),
            "volume": ("regularMarketVolume", "volume"),
            "market_cap": ("marketCap",),
            "pe_ratio": ("trailingPE", "forwardPE"),
            "dividend_yield": ("dividendYield",),
            "beta": ("beta",),
        }

        for metric in metrics:
            if metric == "company_info":
                result["company_info"] = {
                    "sector": info.get("sector"),
                    "industry": info.get("industry"),
                    "description": info.get("longBusinessSummary", "")[:500],
                    "website": info.get("website"),
                    "employees": info.get("fullTimeEmployees"),
                }
                continue

            if metric in metric_mapping:
                # Try each possible field name
                for field_name in metric_mapping[metric]:
                    value = info.get(field_name)
                    if value is not None:
                        result[metric] = value
                        break
                else:
                    result[metric] = None

        # Calculate some derived values if we have the data
        if "current_price" in result and "52_week_high" in result:
            current = result.get("current_price")
            high = result.get("52_week_high")
            if current and high:
                result["percent_from_52_week_high"] = round(
                    ((current - high) / high) * 100, 2
                )

        if "current_price" in result and "52_week_low" in result:
            current = result.get("current_price")
            low = result.get("52_week_low")
            if current and low:
                result["percent_from_52_week_low"] = round(
                    ((current - low) / low) * 100, 2
                )

        return result
