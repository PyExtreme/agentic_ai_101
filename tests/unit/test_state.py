"""
Unit tests for agent state management.

Tests:
- State initialization
- Step addition
- State transitions
- Termination checking
- Serialization
"""

import pytest
from datetime import datetime, timedelta

from reasoning_agent.core.state import (
    AgentState,
    ReasoningStep,
    ToolCall,
    TerminationReason,
    StopConditions,
    TerminationChecker,
)


class TestAgentState:
    """Tests for AgentState."""

    def test_initial_state(self) -> None:
        """Test state initialization."""
        state = AgentState.initial("Test query")

        assert state.query == "Test query"
        assert state.trace_id is not None
        assert state.current_iteration == 0
        assert state.is_terminal is False
        assert state.final_answer is None
        assert len(state.steps) == 0

    def test_add_step(self) -> None:
        """Test adding a reasoning step."""
        state = AgentState.initial("Test")

        step = ReasoningStep(
            iteration=0,
            thought="Test thought",
            thought_tokens=100,
        )

        state.add_step(step)

        assert len(state.steps) == 1
        assert state.current_iteration == 1
        assert state.total_tokens == 100

    def test_finalize_completed(self) -> None:
        """Test finalizing with answer."""
        state = AgentState.initial("Test")

        state.finalize("The answer", TerminationReason.COMPLETED)

        assert state.is_terminal is True
        assert state.final_answer == "The answer"
        assert state.termination_reason == TerminationReason.COMPLETED

    def test_finalize_error(self) -> None:
        """Test finalizing with error."""
        state = AgentState.initial("Test")
        state.add_error("Something went wrong")

        state.finalize(None, TerminationReason.ERROR)

        assert state.is_terminal is True
        assert state.final_answer is None
        assert state.termination_reason == TerminationReason.ERROR
        assert "Something went wrong" in state.errors

    def test_elapsed_seconds(self) -> None:
        """Test elapsed time calculation."""
        state = AgentState.initial("Test")

        # Should be very small but positive
        elapsed = state.elapsed_seconds
        assert elapsed >= 0
        assert elapsed < 1.0

    def test_get_history_for_prompt(self) -> None:
        """Test history formatting for prompt."""
        state = AgentState.initial("Test")

        step = ReasoningStep(
            iteration=0,
            thought="I need to search",
            action=ToolCall(tool="web_search", parameters={"query": "test"}),
            observation="Search results...",
            thought_tokens=50,
        )
        state.add_step(step)

        history = state.get_history_for_prompt()

        assert len(history) == 1
        assert history[0]["thought"] == "I need to search"
        assert history[0]["action"]["tool"] == "web_search"
        assert history[0]["observation"] == "Search results..."

    def test_to_dict_serialization(self) -> None:
        """Test JSON serialization."""
        state = AgentState.initial("Test query")

        step = ReasoningStep(
            iteration=0,
            thought="Test",
            action=ToolCall(tool="test", parameters={"a": 1}),
            observation="Result",
            thought_tokens=10,
        )
        state.add_step(step)
        state.finalize("Answer", TerminationReason.COMPLETED)

        data = state.to_dict()

        assert data["query"] == "Test query"
        assert data["final_answer"] == "Answer"
        assert data["termination_reason"] == "completed"
        assert len(data["steps"]) == 1


class TestToolCall:
    """Tests for ToolCall."""

    def test_creation(self) -> None:
        """Test tool call creation."""
        call = ToolCall(
            tool="calculator",
            parameters={"expression": "2+2"},
        )

        assert call.tool == "calculator"
        assert call.parameters == {"expression": "2+2"}

    def test_to_dict(self) -> None:
        """Test dictionary conversion."""
        call = ToolCall(tool="test", parameters={"a": 1, "b": "two"})
        data = call.to_dict()

        assert data["tool"] == "test"
        assert data["parameters"]["a"] == 1
        assert data["parameters"]["b"] == "two"

    def test_from_dict(self) -> None:
        """Test creation from dictionary."""
        data = {"tool": "search", "parameters": {"query": "test"}}
        call = ToolCall.from_dict(data)

        assert call.tool == "search"
        assert call.parameters["query"] == "test"

    def test_immutability(self) -> None:
        """Test that ToolCall is immutable."""
        call = ToolCall(tool="test", parameters={"a": 1})

        with pytest.raises(AttributeError):
            call.tool = "other"


class TestTerminationChecker:
    """Tests for TerminationChecker."""

    def test_max_iterations(self) -> None:
        """Test iteration limit."""
        conditions = StopConditions(max_iterations=3)
        checker = TerminationChecker(conditions)

        state = AgentState.initial("Test")
        state.current_iteration = 3

        result = checker.check(state)
        assert result == TerminationReason.MAX_ITERATIONS

    def test_max_iterations_not_reached(self) -> None:
        """Test iteration limit not reached."""
        conditions = StopConditions(max_iterations=5)
        checker = TerminationChecker(conditions)

        state = AgentState.initial("Test")
        state.current_iteration = 2

        result = checker.check(state)
        assert result is None

    def test_max_tokens(self) -> None:
        """Test token limit."""
        conditions = StopConditions(max_tokens=1000)
        checker = TerminationChecker(conditions)

        state = AgentState.initial("Test")
        state.total_tokens = 1500

        result = checker.check(state)
        assert result == TerminationReason.MAX_TOKENS

    def test_consecutive_errors(self) -> None:
        """Test consecutive error limit."""
        conditions = StopConditions(max_consecutive_errors=3)
        checker = TerminationChecker(conditions)

        state = AgentState.initial("Test")

        # Record errors
        checker.record_error()
        assert checker.check(state) is None

        checker.record_error()
        assert checker.check(state) is None

        checker.record_error()
        assert checker.check(state) == TerminationReason.ERROR

    def test_clear_errors(self) -> None:
        """Test error clearing on success."""
        conditions = StopConditions(max_consecutive_errors=3)
        checker = TerminationChecker(conditions)

        state = AgentState.initial("Test")

        checker.record_error()
        checker.record_error()
        checker.clear_errors()  # Success resets counter
        checker.record_error()
        checker.record_error()

        # Should not terminate (only 2 consecutive)
        assert checker.check(state) is None
