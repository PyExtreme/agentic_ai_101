"""
Pytest configuration and fixtures.

Provides:
- Mock LLM client for testing without API calls
- Test tool implementations
- Sample states and traces
"""

import pytest
from unittest.mock import AsyncMock, MagicMock
from typing import Any

from reasoning_agent.config.settings import Settings
from reasoning_agent.core.state import AgentState, ReasoningStep, ToolCall
from reasoning_agent.llm.client import LLMClient, LLMResponse
from reasoning_agent.tools.base import BaseTool, ToolInput, ToolOutput
from reasoning_agent.tools.registry import ToolRegistry


@pytest.fixture
def test_settings() -> Settings:
    """Settings for testing (no real API calls)."""
    return Settings(
        llm_provider="anthropic",
        llm_model="test-model",
        llm_api_key="test-key",
        max_iterations=5,
        max_time_seconds=30.0,
        save_traces=False,
    )


@pytest.fixture
def mock_llm_response() -> LLMResponse:
    """Sample LLM response."""
    return LLMResponse(
        content="Thought: I need to search for information.\nAction: {\"tool\": \"test_tool\", \"parameters\": {\"query\": \"test\"}}",
        input_tokens=100,
        output_tokens=50,
        model="test-model",
        finish_reason="stop",
    )


@pytest.fixture
def mock_llm_client(mock_llm_response: LLMResponse) -> MagicMock:
    """Mock LLM client that returns predefined responses."""
    client = MagicMock(spec=LLMClient)
    client.complete = AsyncMock(return_value=mock_llm_response)
    return client


class TestToolInput(ToolInput):
    """Simple test tool input."""
    query: str


class TestTool(BaseTool[TestToolInput]):
    """Simple tool for testing."""

    @property
    def name(self) -> str:
        return "test_tool"

    @property
    def description(self) -> str:
        return "A test tool for unit testing."

    @property
    def input_schema(self) -> type[TestToolInput]:
        return TestToolInput

    async def execute(self, input_data: TestToolInput) -> ToolOutput:
        return ToolOutput(
            success=True,
            data={"result": f"Result for: {input_data.query}"},
        )


@pytest.fixture
def test_tool() -> TestTool:
    """A simple test tool."""
    return TestTool()


@pytest.fixture
def test_registry(test_tool: TestTool) -> ToolRegistry:
    """Registry with test tool."""
    registry = ToolRegistry()
    registry.register(test_tool)
    return registry


@pytest.fixture
def sample_state() -> AgentState:
    """Sample agent state for testing."""
    state = AgentState.initial("What is the weather?")

    # Add a sample step
    state.add_step(
        ReasoningStep(
            iteration=0,
            thought="I need to find weather information.",
            action=ToolCall(
                tool="test_tool",
                parameters={"query": "weather today"},
                raw_json='{"tool": "test_tool", "parameters": {"query": "weather today"}}',
            ),
            observation='{"result": "Sunny, 72F"}',
            thought_tokens=50,
            action_latency_ms=100,
        )
    )

    return state


@pytest.fixture
def completed_state(sample_state: AgentState) -> AgentState:
    """Sample completed agent state."""
    from reasoning_agent.core.state import TerminationReason

    sample_state.finalize(
        "The weather today is sunny with a temperature of 72F.",
        TerminationReason.COMPLETED,
    )
    return sample_state
