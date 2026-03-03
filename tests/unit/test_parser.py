"""
Unit tests for the output parser.

Tests:
- Thought extraction
- Action parsing
- Final answer extraction
- JSON repair
- Error handling
"""

import pytest

from reasoning_agent.core.parser import (
    OutputParser,
    ParsedOutput,
    ThoughtParseError,
    ActionParseError,
    InvalidToolCallError,
)


class TestOutputParser:
    """Tests for OutputParser."""

    @pytest.fixture
    def parser(self) -> OutputParser:
        """Parser with known tools."""
        return OutputParser(available_tools=["web_search", "calculator", "finance_data"])

    def test_parse_thought_and_action(self, parser: OutputParser) -> None:
        """Test parsing thought with action."""
        output = """Thought: I need to search for current information.
Action: {"tool": "web_search", "parameters": {"query": "test"}}"""

        result = parser.parse(output)

        assert result.thought == "I need to search for current information."
        assert result.action is not None
        assert result.action.tool == "web_search"
        assert result.action.parameters == {"query": "test"}
        assert result.final_answer is None

    def test_parse_thought_and_final_answer(self, parser: OutputParser) -> None:
        """Test parsing thought with final answer."""
        output = """Thought: I now have enough information to answer.
Final Answer: The answer is 42."""

        result = parser.parse(output)

        assert result.thought == "I now have enough information to answer."
        assert result.action is None
        assert result.final_answer == "The answer is 42."

    def test_parse_multiline_thought(self, parser: OutputParser) -> None:
        """Test parsing multi-line thought."""
        output = """Thought: I need to analyze this query.
It requires multiple steps:
1. First step
2. Second step
Action: {"tool": "calculator", "parameters": {"expression": "2+2"}}"""

        result = parser.parse(output)

        assert "I need to analyze this query" in result.thought
        assert "First step" in result.thought
        assert result.action is not None
        assert result.action.tool == "calculator"

    def test_parse_json_with_single_quotes(self, parser: OutputParser) -> None:
        """Test JSON repair for single quotes."""
        output = """Thought: Testing.
Action: {'tool': 'web_search', 'parameters': {'query': 'test'}}"""

        result = parser.parse(output)

        assert result.action is not None
        assert result.action.tool == "web_search"

    def test_parse_json_with_trailing_comma(self, parser: OutputParser) -> None:
        """Test JSON repair for trailing commas."""
        output = """Thought: Testing.
Action: {"tool": "calculator", "parameters": {"expression": "2+2",}}"""

        result = parser.parse(output)

        assert result.action is not None
        assert result.action.tool == "calculator"

    def test_parse_invalid_tool_name(self, parser: OutputParser) -> None:
        """Test error for unknown tool."""
        output = """Thought: Testing.
Action: {"tool": "unknown_tool", "parameters": {}}"""

        with pytest.raises(InvalidToolCallError) as exc_info:
            parser.parse(output)

        assert "unknown_tool" in str(exc_info.value)
        assert "Available tools" in str(exc_info.value)

    def test_parse_malformed_json(self, parser: OutputParser) -> None:
        """Test error for completely malformed JSON."""
        output = """Thought: Testing.
Action: {this is not json at all}"""

        with pytest.raises(ActionParseError):
            parser.parse(output)

    def test_parse_without_thought_prefix(self, parser: OutputParser) -> None:
        """Test parsing when Thought: prefix is missing."""
        output = """I need to search for information about this topic.
Action: {"tool": "web_search", "parameters": {"query": "test"}}"""

        result = parser.parse(output)

        assert "search for information" in result.thought
        assert result.action is not None

    def test_parse_alternative_action_field_names(self) -> None:
        """Test parsing with 'name' instead of 'tool'."""
        parser = OutputParser(available_tools=["web_search"])
        output = """Thought: Testing.
Action: {"name": "web_search", "parameters": {"query": "test"}}"""

        result = parser.parse(output)

        assert result.action is not None
        assert result.action.tool == "web_search"

    def test_parse_missing_parameters(self, parser: OutputParser) -> None:
        """Test parsing action without parameters (should default to empty)."""
        output = """Thought: Testing.
Action: {"tool": "web_search"}"""

        result = parser.parse(output)

        assert result.action is not None
        assert result.action.parameters == {}

    def test_parse_complex_final_answer(self, parser: OutputParser) -> None:
        """Test parsing multi-paragraph final answer."""
        output = """Thought: Summarizing findings.
Final Answer: Here is my analysis:

**Key Points:**
1. First point
2. Second point

The conclusion is that everything works correctly."""

        result = parser.parse(output)

        assert "Key Points" in result.final_answer
        assert "First point" in result.final_answer

    def test_format_parse_error_for_retry(self, parser: OutputParser) -> None:
        """Test error message formatting for LLM retry."""
        from reasoning_agent.core.parser import ThoughtParseError

        error = ThoughtParseError("Test error", raw_output="bad output")
        message = parser.format_parse_error_for_retry(error)

        assert "PARSE ERROR" in message
        assert "Thought:" in message  # Format hint included
