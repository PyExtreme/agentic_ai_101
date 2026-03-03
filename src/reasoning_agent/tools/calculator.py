"""
Calculator tool for mathematical computations.

This tool provides safe mathematical expression evaluation.
Critical for agents because LLMs are notoriously bad at arithmetic.

Design decisions:
- Uses AST parsing for safety (not eval())
- Whitelist of allowed operations
- Support for common math functions
- Clear error messages for invalid expressions

Security note:
Never use eval() directly on user input. This tool uses
ast.parse() to validate expressions before evaluation.
"""

import ast
import math
import operator
from typing import Any

from pydantic import Field

from reasoning_agent.tools.base import BaseTool, ToolInput, ToolOutput
from reasoning_agent.utils.logging import get_logger

logger = get_logger(__name__)


class CalculatorInput(ToolInput):
    """
    Input schema for calculator tool.

    Attributes:
        expression: Mathematical expression to evaluate
        precision: Decimal places for rounding result
    """

    expression: str = Field(
        description=(
            "Mathematical expression to evaluate. Supports: +, -, *, /, **, "
            "%, sqrt(), abs(), sin(), cos(), tan(), log(), exp(), round(), "
            "min(), max(). Example: 'sqrt(16) + 2 ** 3'"
        ),
        min_length=1,
        max_length=500,
    )
    precision: int = Field(
        default=6,
        ge=0,
        le=15,
        description="Number of decimal places to round the result to",
    )


class SafeEvaluator(ast.NodeVisitor):
    """
    AST-based expression evaluator with safety constraints.

    Only allows:
    - Numbers (int, float)
    - Basic arithmetic operators
    - Whitelisted math functions
    - Parentheses for grouping

    Does NOT allow:
    - Variable access
    - Function calls to arbitrary functions
    - Attribute access
    - Import statements
    - Any other Python constructs
    """

    # Allowed binary operators
    OPERATORS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }

    # Allowed unary operators
    UNARY_OPERATORS = {
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
    }

    # Allowed functions (whitelisted)
    FUNCTIONS = {
        "abs": abs,
        "round": round,
        "min": min,
        "max": max,
        "sum": sum,
        # Math functions
        "sqrt": math.sqrt,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "asin": math.asin,
        "acos": math.acos,
        "atan": math.atan,
        "log": math.log,
        "log10": math.log10,
        "log2": math.log2,
        "exp": math.exp,
        "pow": math.pow,
        "floor": math.floor,
        "ceil": math.ceil,
        "factorial": math.factorial,
    }

    # Allowed constants
    CONSTANTS = {
        "pi": math.pi,
        "e": math.e,
        "inf": math.inf,
    }

    def visit_Constant(self, node: ast.Constant) -> Any:
        """Handle numeric constants."""
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"Unsupported constant type: {type(node.value)}")

    def visit_Num(self, node: ast.Num) -> Any:
        """Handle numeric literals (Python < 3.8 compatibility)."""
        return node.n

    def visit_Name(self, node: ast.Name) -> Any:
        """Handle named constants (pi, e)."""
        if node.id in self.CONSTANTS:
            return self.CONSTANTS[node.id]
        raise ValueError(
            f"Unknown variable: {node.id}. "
            f"Allowed constants: {list(self.CONSTANTS.keys())}"
        )

    def visit_BinOp(self, node: ast.BinOp) -> Any:
        """Handle binary operations (+, -, *, /, etc.)."""
        left = self.visit(node.left)
        right = self.visit(node.right)

        op_type = type(node.op)
        if op_type not in self.OPERATORS:
            raise ValueError(f"Unsupported operator: {op_type.__name__}")

        try:
            return self.OPERATORS[op_type](left, right)
        except ZeroDivisionError:
            raise ValueError("Division by zero")
        except OverflowError:
            raise ValueError("Result too large")

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Any:
        """Handle unary operations (+x, -x)."""
        operand = self.visit(node.operand)

        op_type = type(node.op)
        if op_type not in self.UNARY_OPERATORS:
            raise ValueError(f"Unsupported unary operator: {op_type.__name__}")

        return self.UNARY_OPERATORS[op_type](operand)

    def visit_Call(self, node: ast.Call) -> Any:
        """Handle function calls (sqrt, sin, etc.)."""
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only direct function calls are allowed")

        func_name = node.func.id
        if func_name not in self.FUNCTIONS:
            raise ValueError(
                f"Unknown function: {func_name}. "
                f"Allowed functions: {list(self.FUNCTIONS.keys())}"
            )

        args = [self.visit(arg) for arg in node.args]

        try:
            return self.FUNCTIONS[func_name](*args)
        except (ValueError, TypeError) as e:
            raise ValueError(f"Error in {func_name}(): {e}")

    def visit_Tuple(self, node: ast.Tuple) -> tuple[Any, ...]:
        """Handle tuples for multi-argument functions."""
        return tuple(self.visit(elt) for elt in node.elts)

    def visit_List(self, node: ast.List) -> list[Any]:
        """Handle lists for functions like sum([1,2,3])."""
        return [self.visit(elt) for elt in node.elts]

    def visit_Expression(self, node: ast.Expression) -> Any:
        """Handle the top-level expression node."""
        return self.visit(node.body)

    def generic_visit(self, node: ast.AST) -> Any:
        """Reject any node type not explicitly handled."""
        raise ValueError(
            f"Unsupported expression element: {type(node).__name__}. "
            "Only arithmetic expressions and math functions are allowed."
        )


def safe_eval(expression: str) -> float:
    """
    Safely evaluate a mathematical expression.

    Args:
        expression: Mathematical expression string

    Returns:
        Computed result

    Raises:
        ValueError: If expression is invalid or unsafe
    """
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"Invalid expression syntax: {e}")

    evaluator = SafeEvaluator()
    return evaluator.visit(tree)


class CalculatorTool(BaseTool[CalculatorInput]):
    """
    Calculator tool for mathematical computations.

    Use this tool when you need to:
    - Perform arithmetic calculations
    - Compute percentages or ratios
    - Use mathematical functions (sqrt, sin, log, etc.)
    - Ensure accurate numerical results

    LLMs are prone to arithmetic errors, especially with:
    - Large numbers
    - Percentages
    - Multi-step calculations

    Always use this tool for calculations rather than computing mentally.

    Example usage by LLM:
        Action: {
            "tool": "calculator",
            "parameters": {
                "expression": "(875.28 - 974.00) / 974.00 * 100",
                "precision": 2
            }
        }
    """

    @property
    def name(self) -> str:
        return "calculator"

    @property
    def description(self) -> str:
        return (
            "Evaluate mathematical expressions. Use this for any calculations - "
            "LLMs are prone to arithmetic errors. Supports: +, -, *, /, **, %, "
            "sqrt(), abs(), sin(), cos(), tan(), log(), exp(), round(), min(), max(). "
            "Constants: pi, e. Example: 'sqrt(16) + 2 ** 3' returns 12.0"
        )

    @property
    def input_schema(self) -> type[CalculatorInput]:
        return CalculatorInput

    async def execute(self, input_data: CalculatorInput) -> ToolOutput:
        """
        Evaluate the mathematical expression.
        """
        logger.debug("calculator_evaluating", expression=input_data.expression)

        try:
            result = safe_eval(input_data.expression)

            # Handle special float values
            if math.isinf(result):
                return ToolOutput(
                    success=True,
                    data={
                        "expression": input_data.expression,
                        "result": "infinity" if result > 0 else "-infinity",
                        "is_infinite": True,
                    },
                )

            if math.isnan(result):
                return ToolOutput(
                    success=False,
                    error="Result is undefined (NaN)",
                )

            # Round to requested precision
            rounded_result = round(result, input_data.precision)

            return ToolOutput(
                success=True,
                data={
                    "expression": input_data.expression,
                    "result": rounded_result,
                    "precision": input_data.precision,
                },
            )

        except ValueError as e:
            return ToolOutput(
                success=False,
                error=str(e),
                metadata={"expression": input_data.expression},
            )

        except Exception as e:
            logger.error(
                "calculator_error",
                expression=input_data.expression,
                error=str(e),
            )
            return ToolOutput(
                success=False,
                error=f"Calculation error: {str(e)}",
                metadata={"expression": input_data.expression},
            )
