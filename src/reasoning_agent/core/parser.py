"""
LLM output parsing for ReAct agent.

This module handles the critical task of parsing unstructured LLM output
into structured data (thoughts, actions, final answers).

Key challenges:
1. LLMs don't always follow format instructions perfectly
2. JSON in LLM output may have syntax errors
3. We need to gracefully handle malformed output

Design decisions:
1. Multiple parsing strategies (regex, JSON extraction, repair)
2. Explicit error types for different failure modes
3. JSON repair attempts before giving up
4. Preserve raw output for debugging
"""

import json
import re
from dataclasses import dataclass
from typing import Any

from reasoning_agent.core.state import ToolCall


class ParseError(Exception):
    """Base exception for parsing failures."""

    def __init__(self, message: str, raw_output: str):
        super().__init__(message)
        self.raw_output = raw_output


class ThoughtParseError(ParseError):
    """Failed to extract thought from LLM output."""

    pass


class ActionParseError(ParseError):
    """Failed to parse action JSON from LLM output."""

    pass


class InvalidToolCallError(ParseError):
    """Parsed JSON but it's not a valid tool call structure."""

    pass


@dataclass
class ParsedOutput:
    """
    Result of parsing LLM output.

    Exactly one of action or final_answer will be set.

    Attributes:
        thought: The reasoning text
        action: Tool call if LLM wants to use a tool
        final_answer: Final response if LLM is done reasoning
        raw_output: Original LLM output for debugging
    """

    thought: str
    action: ToolCall | None = None
    final_answer: str | None = None
    raw_output: str = ""


class OutputParser:
    """
    Parses LLM output into structured components.

    The parser attempts multiple strategies:
    1. Regex-based extraction for thoughts and actions
    2. JSON extraction and validation for tool calls
    3. JSON repair for common LLM JSON errors

    Usage:
        parser = OutputParser(available_tools=["web_search", "calculator"])
        result = parser.parse(llm_output)
        if result.action:
            # Execute tool
        elif result.final_answer:
            # Return answer
    """

    # Regex patterns for ReAct format
    THOUGHT_PATTERN = re.compile(
        r"Thought:\s*(.+?)(?=Action:|Final Answer:|$)",
        re.DOTALL | re.IGNORECASE,
    )
    ACTION_PATTERN = re.compile(
        r"Action:\s*({.+?})\s*(?=Thought:|Final Answer:|Observation:|$)",
        re.DOTALL | re.IGNORECASE,
    )
    FINAL_ANSWER_PATTERN = re.compile(
        r"Final Answer:\s*(.+?)$",
        re.DOTALL | re.IGNORECASE,
    )

    def __init__(self, available_tools: list[str] | None = None):
        """
        Initialize parser with list of valid tool names.

        Args:
            available_tools: List of valid tool names for validation.
                           If None, any tool name is accepted.
        """
        self.available_tools = set(available_tools) if available_tools else None

    def parse(self, output: str) -> ParsedOutput:
        """
        Parse LLM output into structured components.

        Args:
            output: Raw LLM output text

        Returns:
            ParsedOutput with thought and either action or final_answer

        Raises:
            ThoughtParseError: If no thought can be extracted
            ActionParseError: If action JSON is malformed
            InvalidToolCallError: If tool call structure is invalid
        """
        output = output.strip()

        # Extract thought (required)
        thought = self._extract_thought(output)

        # Check for final answer first
        final_answer = self._extract_final_answer(output)
        if final_answer:
            return ParsedOutput(
                thought=thought,
                final_answer=final_answer,
                raw_output=output,
            )

        # Try to extract action
        action = self._extract_action(output)
        if action:
            return ParsedOutput(
                thought=thought,
                action=action,
                raw_output=output,
            )

        # If no action and no final answer, treat as thought-only
        # This can happen when LLM is still reasoning
        return ParsedOutput(
            thought=thought,
            raw_output=output,
        )

    def _extract_thought(self, output: str) -> str:
        """
        Extract thought from LLM output.

        Attempts multiple strategies:
        1. Regex match for "Thought:" prefix
        2. If no prefix, use first substantial text block

        Args:
            output: Raw LLM output

        Returns:
            Extracted thought text

        Raises:
            ThoughtParseError: If no thought can be extracted
        """
        # Try regex pattern
        match = self.THOUGHT_PATTERN.search(output)
        if match:
            thought = match.group(1).strip()
            if thought:
                return thought

        # Fallback: If output doesn't have explicit markers,
        # but has content before any JSON, use that as thought
        json_start = output.find("{")
        if json_start > 0:
            potential_thought = output[:json_start].strip()
            # Remove common prefixes
            for prefix in ["Thought:", "I think", "Let me"]:
                if potential_thought.lower().startswith(prefix.lower()):
                    potential_thought = potential_thought[len(prefix) :].strip()
            if potential_thought:
                return potential_thought

        # If output is just the thought with no markers
        if not any(marker in output.lower() for marker in ["action:", "final answer:", "{"]):
            return output.strip()

        raise ThoughtParseError(
            "Could not extract thought from LLM output. "
            "Expected format: 'Thought: <reasoning>'",
            raw_output=output,
        )

    def _extract_final_answer(self, output: str) -> str | None:
        """
        Extract final answer if present.

        Args:
            output: Raw LLM output

        Returns:
            Final answer text or None if not present
        """
        match = self.FINAL_ANSWER_PATTERN.search(output)
        if match:
            return match.group(1).strip()
        return None

    def _extract_action(self, output: str) -> ToolCall | None:
        """
        Extract and parse action JSON from LLM output.

        Attempts:
        1. Regex extraction of JSON block
        2. Direct JSON parsing
        3. JSON repair for common errors

        Args:
            output: Raw LLM output

        Returns:
            ToolCall if valid action found, None otherwise

        Raises:
            ActionParseError: If JSON is malformed
            InvalidToolCallError: If structure is invalid
        """
        # Try regex extraction
        match = self.ACTION_PATTERN.search(output)
        json_str = match.group(1) if match else None

        # Fallback: Find JSON directly
        if not json_str:
            json_str = self._find_json_in_text(output)

        if not json_str:
            return None

        # Parse JSON
        parsed = self._parse_json(json_str)

        # Validate structure
        return self._validate_tool_call(parsed, json_str)

    def _find_json_in_text(self, text: str) -> str | None:
        """
        Find JSON object in text by matching braces.

        This handles cases where the LLM doesn't use the Action: prefix.

        Args:
            text: Text potentially containing JSON

        Returns:
            Extracted JSON string or None
        """
        # Find first { and try to find matching }
        start = text.find("{")
        if start == -1:
            return None

        depth = 0
        for i, char in enumerate(text[start:], start):
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]

        return None

    def _parse_json(self, json_str: str) -> dict[str, Any]:
        """
        Parse JSON string with repair attempts.

        Args:
            json_str: JSON string to parse

        Returns:
            Parsed dictionary

        Raises:
            ActionParseError: If JSON cannot be parsed
        """
        # First try: Direct parse
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            pass

        # Second try: Repair common issues
        repaired = self._repair_json(json_str)
        try:
            return json.loads(repaired)
        except json.JSONDecodeError as e:
            raise ActionParseError(
                f"Failed to parse action JSON: {e}. "
                f"Attempted repair but JSON is still invalid.",
                raw_output=json_str,
            ) from e

    def _repair_json(self, json_str: str) -> str:
        """
        Attempt to repair common JSON errors from LLMs.

        Common issues:
        1. Single quotes instead of double quotes
        2. Trailing commas
        3. Unquoted keys
        4. JavaScript-style comments

        Args:
            json_str: Potentially malformed JSON

        Returns:
            Repaired JSON string
        """
        repaired = json_str

        # Replace single quotes with double quotes (careful with apostrophes)
        # Only replace single quotes that look like string delimiters
        repaired = re.sub(r"'([^']*)'", r'"\1"', repaired)

        # Remove trailing commas before } or ]
        repaired = re.sub(r",\s*([}\]])", r"\1", repaired)

        # Remove JavaScript comments
        repaired = re.sub(r"//.*$", "", repaired, flags=re.MULTILINE)
        repaired = re.sub(r"/\*.*?\*/", "", repaired, flags=re.DOTALL)

        # Fix unquoted keys (basic: word followed by :)
        repaired = re.sub(r"(\s*)(\w+)(\s*):", r'\1"\2"\3:', repaired)

        return repaired

    def _validate_tool_call(
        self,
        parsed: dict[str, Any],
        raw_json: str,
    ) -> ToolCall:
        """
        Validate parsed JSON as a tool call.

        Expected structure:
        {
            "tool": "tool_name",
            "parameters": {...}
        }

        Args:
            parsed: Parsed JSON dictionary
            raw_json: Original JSON string for debugging

        Returns:
            Validated ToolCall

        Raises:
            InvalidToolCallError: If structure is invalid
        """
        # Check for required 'tool' field
        if "tool" not in parsed:
            # Try alternative field names
            tool_name = parsed.get("name") or parsed.get("function") or parsed.get("action")
            if not tool_name:
                raise InvalidToolCallError(
                    "Tool call JSON missing 'tool' field. "
                    "Expected: {\"tool\": \"name\", \"parameters\": {...}}",
                    raw_output=raw_json,
                )
            parsed["tool"] = tool_name

        tool_name = parsed["tool"]

        # Validate tool name if we have a whitelist
        if self.available_tools and tool_name not in self.available_tools:
            raise InvalidToolCallError(
                f"Unknown tool '{tool_name}'. "
                f"Available tools: {sorted(self.available_tools)}",
                raw_output=raw_json,
            )

        # Get parameters (default to empty dict)
        parameters = parsed.get("parameters", parsed.get("params", parsed.get("args", {})))

        # Ensure parameters is a dict
        if not isinstance(parameters, dict):
            raise InvalidToolCallError(
                f"Tool call parameters must be a dictionary, got {type(parameters).__name__}",
                raw_output=raw_json,
            )

        return ToolCall(
            tool=tool_name,
            parameters=parameters,
            raw_json=raw_json,
        )

    def format_parse_error_for_retry(self, error: ParseError) -> str:
        """
        Format a parse error as feedback for the LLM to retry.

        This implements the "error as observation" pattern - instead
        of crashing, we tell the LLM what went wrong so it can fix it.

        Args:
            error: The parse error that occurred

        Returns:
            Formatted error message for LLM context
        """
        if isinstance(error, ThoughtParseError):
            return (
                "PARSE ERROR: Could not extract your reasoning. "
                "Please format your response as:\n"
                "Thought: <your reasoning here>\n"
                "Action: {\"tool\": \"tool_name\", \"parameters\": {...}}\n\n"
                "Or if you're ready to answer:\n"
                "Thought: <your reasoning here>\n"
                "Final Answer: <your answer>"
            )

        if isinstance(error, ActionParseError):
            return (
                f"PARSE ERROR: Could not parse your action as JSON. "
                f"Error: {str(error)}\n\n"
                f"Your output was: {error.raw_output[:200]}...\n\n"
                f"Please provide valid JSON in the format:\n"
                f'Action: {{"tool": "tool_name", "parameters": {{"key": "value"}}}}'
            )

        if isinstance(error, InvalidToolCallError):
            return (
                f"INVALID TOOL CALL: {str(error)}\n\n"
                f"Your JSON was: {error.raw_output}\n\n"
                f"Please use the correct format:\n"
                f'Action: {{"tool": "tool_name", "parameters": {{"key": "value"}}}}'
            )

        return f"ERROR: {str(error)}. Please try again with the correct format."
