"""
Base tool abstraction for ReAct agent.

This module defines the contract that all tools must implement.
Using an abstract base class ensures:

1. Consistent interface across all tools
2. Automatic schema generation for LLM context
3. Type safety for inputs and outputs
4. Standardized error handling

Design decisions:
- Pydantic models for input validation (schema generation for free)
- Standardized output structure (success/failure + data)
- Async execution (non-blocking for I/O-bound tools)
- Rich metadata for observability
"""

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, Field


class ToolInput(BaseModel):
    """
    Base class for tool inputs.

    All tool-specific inputs should inherit from this class.
    Pydantic handles validation and JSON schema generation.

    Example:
        class SearchInput(ToolInput):
            query: str = Field(description="Search query")
            max_results: int = Field(default=5, ge=1, le=20)
    """

    model_config = {"extra": "forbid"}  # Reject unexpected fields


InputT = TypeVar("InputT", bound=ToolInput)


class ToolOutput(BaseModel):
    """
    Standardized tool output structure.

    Every tool returns this structure, making it easy to:
    1. Check success/failure
    2. Access data uniformly
    3. Handle errors consistently
    4. Track metadata

    Attributes:
        success: Whether the tool execution succeeded
        data: The actual result data (tool-specific structure)
        error: Error message if success=False
        metadata: Additional info (timing, source URLs, etc.)
    """

    success: bool = Field(description="Whether the tool execution succeeded")
    data: Any = Field(default=None, description="Result data")
    error: str | None = Field(default=None, description="Error message if failed")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata (timing, sources, etc.)",
    )

    def to_observation(self) -> str:
        """
        Format as observation string for LLM context.

        Returns a human-readable string that the LLM can interpret.
        """
        if self.success:
            # Format data as JSON for consistent parsing
            import json

            try:
                data_str = json.dumps(self.data, indent=2, default=str)
            except (TypeError, ValueError):
                data_str = str(self.data)
            return data_str
        else:
            return f"TOOL ERROR: {self.error}"


class BaseTool(ABC, Generic[InputT]):
    """
    Abstract base class for all tools.

    Tools are the agent's interface to the external world.
    Each tool must implement:
    - name: Unique identifier
    - description: What the tool does (shown to LLM)
    - input_schema: Pydantic model for input validation
    - execute: Actual tool logic

    Example:
        class CalculatorTool(BaseTool[CalculatorInput]):
            @property
            def name(self) -> str:
                return "calculator"

            @property
            def description(self) -> str:
                return "Evaluate mathematical expressions"

            @property
            def input_schema(self) -> type[CalculatorInput]:
                return CalculatorInput

            async def execute(self, input_data: CalculatorInput) -> ToolOutput:
                result = eval(input_data.expression)  # Simplified
                return ToolOutput(success=True, data=result)
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """
        Unique tool identifier.

        This is what the LLM will use to reference the tool.
        Should be lowercase, snake_case, descriptive.

        Example: "web_search", "finance_data", "calculator"
        """
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """
        Human-readable description for LLM context.

        Be specific about:
        - What the tool does
        - When to use it
        - What it returns
        - Any limitations

        Example:
            "Search the web for current information. Use this when you
            need recent data that may not be in your training data.
            Returns a list of search results with titles and snippets."
        """
        ...

    @property
    @abstractmethod
    def input_schema(self) -> type[InputT]:
        """
        Pydantic model class for input validation.

        The model's JSON schema will be included in the LLM prompt
        to show available parameters.
        """
        ...

    @abstractmethod
    async def execute(self, input_data: InputT) -> ToolOutput:
        """
        Execute the tool with validated input.

        Args:
            input_data: Validated input (already passed Pydantic validation)

        Returns:
            ToolOutput with success status and data

        This method should:
        1. Never raise exceptions (wrap in ToolOutput with success=False)
        2. Include timing metadata
        3. Handle rate limits gracefully
        """
        ...

    def validate_input(self, parameters: dict[str, Any]) -> InputT:
        """
        Validate raw parameters against input schema.

        Args:
            parameters: Raw parameter dictionary from LLM

        Returns:
            Validated input model instance

        Raises:
            ValidationError: If parameters don't match schema
        """
        return self.input_schema.model_validate(parameters)

    def to_json_schema(self) -> dict[str, Any]:
        """
        Generate JSON Schema for LLM context.

        This schema is included in the system prompt so the LLM
        knows how to call the tool correctly.

        Returns:
            Dictionary with name, description, and parameter schema
        """
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.input_schema.model_json_schema(),
        }

    async def safe_execute(self, parameters: dict[str, Any]) -> ToolOutput:
        """
        Execute tool with error handling wrapper.

        This is the primary entry point for tool execution.
        It handles:
        1. Input validation
        2. Execution timing
        3. Exception catching

        Args:
            parameters: Raw parameter dictionary

        Returns:
            ToolOutput (never raises)
        """
        start_time = datetime.now()

        try:
            # Validate input
            validated_input = self.validate_input(parameters)

            # Execute tool
            result = await self.execute(validated_input)

            # Add timing metadata
            elapsed_ms = (datetime.now() - start_time).total_seconds() * 1000
            result.metadata["execution_time_ms"] = elapsed_ms
            result.metadata["tool_name"] = self.name

            return result

        except Exception as e:
            # Catch all exceptions and return as error
            elapsed_ms = (datetime.now() - start_time).total_seconds() * 1000
            return ToolOutput(
                success=False,
                error=f"{type(e).__name__}: {str(e)}",
                metadata={
                    "tool_name": self.name,
                    "execution_time_ms": elapsed_ms,
                    "error_type": type(e).__name__,
                },
            )
