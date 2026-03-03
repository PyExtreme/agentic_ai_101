"""
Unit tests for tools.

Tests:
- Tool input validation
- Tool output structure
- Calculator safety
- Registry operations
"""

import pytest
import math

from reasoning_agent.tools.base import ToolOutput
from reasoning_agent.tools.calculator import CalculatorTool, CalculatorInput, safe_eval
from reasoning_agent.tools.registry import ToolRegistry, ToolNotFoundError


class TestCalculator:
    """Tests for the calculator tool."""

    @pytest.fixture
    def calculator(self) -> CalculatorTool:
        return CalculatorTool()

    @pytest.mark.asyncio
    async def test_basic_arithmetic(self, calculator: CalculatorTool) -> None:
        """Test basic math operations."""
        input_data = CalculatorInput(expression="2 + 3 * 4")
        result = await calculator.execute(input_data)

        assert result.success is True
        assert result.data["result"] == 14

    @pytest.mark.asyncio
    async def test_division(self, calculator: CalculatorTool) -> None:
        """Test division."""
        input_data = CalculatorInput(expression="10 / 4", precision=2)
        result = await calculator.execute(input_data)

        assert result.success is True
        assert result.data["result"] == 2.5

    @pytest.mark.asyncio
    async def test_math_functions(self, calculator: CalculatorTool) -> None:
        """Test math functions."""
        input_data = CalculatorInput(expression="sqrt(16) + abs(-5)")
        result = await calculator.execute(input_data)

        assert result.success is True
        assert result.data["result"] == 9.0

    @pytest.mark.asyncio
    async def test_constants(self, calculator: CalculatorTool) -> None:
        """Test mathematical constants."""
        input_data = CalculatorInput(expression="pi * 2", precision=4)
        result = await calculator.execute(input_data)

        assert result.success is True
        assert abs(result.data["result"] - 6.2832) < 0.001

    @pytest.mark.asyncio
    async def test_division_by_zero(self, calculator: CalculatorTool) -> None:
        """Test division by zero error."""
        input_data = CalculatorInput(expression="1 / 0")
        result = await calculator.execute(input_data)

        assert result.success is False
        assert "Division by zero" in result.error

    @pytest.mark.asyncio
    async def test_invalid_function(self, calculator: CalculatorTool) -> None:
        """Test unknown function error."""
        input_data = CalculatorInput(expression="unknown_func(5)")
        result = await calculator.execute(input_data)

        assert result.success is False
        assert "Unknown function" in result.error

    def test_safe_eval_blocks_dangerous_code(self) -> None:
        """Test that dangerous expressions are blocked."""
        dangerous_expressions = [
            "__import__('os').system('ls')",
            "open('/etc/passwd').read()",
            "eval('1+1')",
            "exec('print(1)')",
            "globals()",
            "locals()",
            "[x for x in range(10)]",  # List comprehensions
        ]

        for expr in dangerous_expressions:
            with pytest.raises(ValueError):
                safe_eval(expr)

    def test_safe_eval_allows_math(self) -> None:
        """Test that valid math expressions work."""
        valid_expressions = [
            ("2 + 2", 4),
            ("10 - 3", 7),
            ("4 * 5", 20),
            ("15 / 3", 5),
            ("2 ** 8", 256),
            ("sqrt(25)", 5),
            ("sin(0)", 0),
            ("cos(0)", 1),
            ("log(e)", 1),
            ("abs(-10)", 10),
            ("max(1, 2, 3)", 3),
            ("min(1, 2, 3)", 1),
        ]

        for expr, expected in valid_expressions:
            result = safe_eval(expr)
            assert abs(result - expected) < 0.0001, f"Failed for {expr}"


class TestToolRegistry:
    """Tests for tool registry."""

    def test_register_tool(self, test_tool, test_registry: ToolRegistry) -> None:
        """Test tool registration."""
        assert "test_tool" in test_registry
        assert len(test_registry) == 1

    def test_duplicate_registration(self, test_tool, test_registry: ToolRegistry) -> None:
        """Test that duplicate registration raises error."""
        with pytest.raises(ValueError) as exc_info:
            test_registry.register(test_tool)

        assert "already registered" in str(exc_info.value)

    def test_get_tool(self, test_tool, test_registry: ToolRegistry) -> None:
        """Test getting a tool by name."""
        tool = test_registry.get("test_tool")
        assert tool is test_tool

    def test_get_unknown_tool(self, test_registry: ToolRegistry) -> None:
        """Test error for unknown tool."""
        with pytest.raises(ToolNotFoundError) as exc_info:
            test_registry.get("unknown")

        assert "unknown" in str(exc_info.value)
        assert "test_tool" in str(exc_info.value)

    def test_get_schemas(self, test_registry: ToolRegistry) -> None:
        """Test schema generation."""
        schemas = test_registry.get_schemas()

        assert len(schemas) == 1
        assert schemas[0]["name"] == "test_tool"
        assert "parameters" in schemas[0]

    @pytest.mark.asyncio
    async def test_execute_tool(self, test_registry: ToolRegistry) -> None:
        """Test tool execution via registry."""
        from reasoning_agent.core.state import ToolCall

        call = ToolCall(
            tool="test_tool",
            parameters={"query": "test query"},
        )

        result = await test_registry.execute(call)

        assert result.success is True
        assert "Result for: test query" in str(result.data)

    @pytest.mark.asyncio
    async def test_execute_unknown_tool(self, test_registry: ToolRegistry) -> None:
        """Test executing unknown tool."""
        from reasoning_agent.core.state import ToolCall

        call = ToolCall(tool="unknown", parameters={})
        result = await test_registry.execute(call)

        assert result.success is False
        assert "not found" in result.error.lower()


class TestToolOutput:
    """Tests for ToolOutput."""

    def test_successful_output_to_observation(self) -> None:
        """Test observation string for success."""
        output = ToolOutput(
            success=True,
            data={"price": 100.50, "currency": "USD"},
        )

        obs = output.to_observation()

        assert "100.5" in obs
        assert "USD" in obs

    def test_error_output_to_observation(self) -> None:
        """Test observation string for error."""
        output = ToolOutput(
            success=False,
            error="Connection timeout",
        )

        obs = output.to_observation()

        assert "TOOL ERROR" in obs
        assert "Connection timeout" in obs
