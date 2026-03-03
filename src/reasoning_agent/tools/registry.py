"""
Tool registry for managing available tools.

The registry is the central hub for tool management:
1. Registration of tools
2. Schema generation for LLM context
3. Tool lookup and dispatch
4. Validation of tool calls

Design decisions:
- Singleton-like pattern (one registry per agent)
- Lazy loading support (tools registered but not instantiated)
- Schema caching for performance
- Clear error messages for invalid tool calls
"""

from typing import Any

from reasoning_agent.tools.base import BaseTool, ToolOutput
from reasoning_agent.core.state import ToolCall
from reasoning_agent.utils.logging import get_logger

logger = get_logger(__name__)


class ToolNotFoundError(Exception):
    """Raised when an unknown tool is requested."""

    def __init__(self, tool_name: str, available_tools: list[str]):
        self.tool_name = tool_name
        self.available_tools = available_tools
        super().__init__(
            f"Tool '{tool_name}' not found. "
            f"Available tools: {', '.join(sorted(available_tools))}"
        )


class ToolRegistry:
    """
    Central registry for available tools.

    The registry provides:
    1. Tool registration and lookup
    2. JSON schema generation for LLM prompts
    3. Tool call dispatch with validation

    Usage:
        registry = ToolRegistry()
        registry.register(WebSearchTool())
        registry.register(CalculatorTool())

        # Get schemas for LLM prompt
        schemas = registry.get_schemas()

        # Execute a tool call
        result = await registry.execute(tool_call)
    """

    def __init__(self) -> None:
        """Initialize empty registry."""
        self._tools: dict[str, BaseTool[Any]] = {}
        self._schema_cache: list[dict[str, Any]] | None = None

    def register(self, tool: BaseTool[Any]) -> None:
        """
        Register a tool with the registry.

        Args:
            tool: Tool instance to register

        Raises:
            ValueError: If a tool with the same name is already registered
        """
        if tool.name in self._tools:
            raise ValueError(
                f"Tool '{tool.name}' is already registered. "
                "Use a unique name for each tool."
            )

        self._tools[tool.name] = tool
        self._schema_cache = None  # Invalidate cache

        logger.info("tool_registered", tool_name=tool.name)

    def unregister(self, tool_name: str) -> None:
        """
        Remove a tool from the registry.

        Args:
            tool_name: Name of tool to remove
        """
        if tool_name in self._tools:
            del self._tools[tool_name]
            self._schema_cache = None
            logger.info("tool_unregistered", tool_name=tool_name)

    def get(self, tool_name: str) -> BaseTool[Any]:
        """
        Get a tool by name.

        Args:
            tool_name: Name of the tool

        Returns:
            The tool instance

        Raises:
            ToolNotFoundError: If tool doesn't exist
        """
        if tool_name not in self._tools:
            raise ToolNotFoundError(tool_name, list(self._tools.keys()))
        return self._tools[tool_name]

    def get_tool_names(self) -> list[str]:
        """Get list of all registered tool names."""
        return list(self._tools.keys())

    def get_schemas(self) -> list[dict[str, Any]]:
        """
        Get JSON schemas for all registered tools.

        Returns cached schemas for performance.

        Returns:
            List of tool schemas for LLM context
        """
        if self._schema_cache is None:
            self._schema_cache = [tool.to_json_schema() for tool in self._tools.values()]
        return self._schema_cache

    def get_schemas_for_prompt(self) -> str:
        """
        Format tool schemas as string for prompt inclusion.

        Returns:
            Formatted string describing all available tools
        """
        lines = []
        for tool in self._tools.values():
            lines.append(f"## {tool.name}")
            lines.append(tool.description)
            lines.append("")
            lines.append("Parameters:")

            schema = tool.input_schema.model_json_schema()
            properties = schema.get("properties", {})
            required = schema.get("required", [])

            for prop_name, prop_schema in properties.items():
                is_required = prop_name in required
                prop_type = prop_schema.get("type", "any")
                description = prop_schema.get("description", "")
                default = prop_schema.get("default")

                req_marker = "(required)" if is_required else f"(optional, default: {default})"
                lines.append(f"  - {prop_name}: {prop_type} {req_marker}")
                if description:
                    lines.append(f"    {description}")

            lines.append("")

        return "\n".join(lines)

    async def execute(self, tool_call: ToolCall) -> ToolOutput:
        """
        Execute a tool call.

        This is the primary dispatch method that:
        1. Looks up the tool
        2. Validates parameters
        3. Executes the tool
        4. Returns standardized output

        Args:
            tool_call: Parsed tool call from LLM

        Returns:
            ToolOutput with result or error
        """
        logger.info(
            "tool_execution_started",
            tool=tool_call.tool,
            parameters=tool_call.parameters,
        )

        try:
            tool = self.get(tool_call.tool)
        except ToolNotFoundError as e:
            logger.warning("tool_not_found", tool=tool_call.tool)
            return ToolOutput(
                success=False,
                error=str(e),
                metadata={"tool_name": tool_call.tool},
            )

        result = await tool.safe_execute(tool_call.parameters)

        logger.info(
            "tool_execution_completed",
            tool=tool_call.tool,
            success=result.success,
            execution_time_ms=result.metadata.get("execution_time_ms"),
        )

        return result

    def __len__(self) -> int:
        """Return number of registered tools."""
        return len(self._tools)

    def __contains__(self, tool_name: str) -> bool:
        """Check if a tool is registered."""
        return tool_name in self._tools


def create_default_registry() -> ToolRegistry:
    """
    Create a registry with default tools.

    This is a convenience function that creates a registry
    with commonly used tools pre-registered.

    Returns:
        ToolRegistry with default tools
    """
    from reasoning_agent.tools.calculator import CalculatorTool
    from reasoning_agent.tools.finance import FinanceTool
    from reasoning_agent.tools.web_search import WebSearchTool

    registry = ToolRegistry()
    registry.register(WebSearchTool())
    registry.register(FinanceTool())
    registry.register(CalculatorTool())

    return registry
