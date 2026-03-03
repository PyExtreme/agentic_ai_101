"""
Agent state management for ReAct loop.

This module defines the core data structures that track agent execution state.
Key design decisions:

1. IMMUTABILITY: ReasoningStep and ToolCall are frozen dataclasses.
   This enables safe state snapshots for debugging and replay.

2. APPEND-ONLY HISTORY: Steps are never modified, only appended.
   This creates an audit trail of all agent decisions.

3. SERIALIZABLE: All state can be serialized to JSON for persistence.
   Enables long-running agents and crash recovery.

4. OBSERVABLE: Rich metadata enables detailed observability.
   Every state transition can be logged and analyzed.
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any
import uuid
import json


class TerminationReason(str, Enum):
    """
    Reasons why an agent run terminated.

    Using str mixin for JSON serialization compatibility.
    """

    COMPLETED = "completed"  # Normal completion with final answer
    MAX_ITERATIONS = "max_iterations"  # Hit iteration limit
    MAX_TIME = "max_time"  # Hit time limit
    MAX_TOKENS = "max_tokens"  # Hit token budget
    ERROR = "error"  # Unrecoverable error
    USER_ABORT = "user_abort"  # External termination


@dataclass(frozen=True)
class ToolCall:
    """
    Represents a parsed tool call from LLM output.

    Frozen to ensure immutability - once created, a tool call
    cannot be modified, providing a reliable audit trail.

    Attributes:
        tool: Name of the tool to invoke (must match registry)
        parameters: Validated parameters for the tool
        raw_json: Original JSON string for debugging parse issues
    """

    tool: str
    parameters: dict[str, Any]
    raw_json: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "tool": self.tool,
            "parameters": self.parameters,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ToolCall":
        """Create from dictionary."""
        return cls(
            tool=data["tool"],
            parameters=data.get("parameters", {}),
            raw_json=json.dumps(data),
        )


@dataclass(frozen=True)
class ReasoningStep:
    """
    Single iteration of the ReAct loop.

    Captures the complete Thought → Action → Observation cycle
    with timing and token metadata for observability.

    Frozen to ensure historical steps cannot be modified,
    maintaining integrity of the reasoning trace.

    Attributes:
        iteration: Zero-indexed iteration number
        thought: The LLM's reasoning text
        action: Tool call if the LLM decided to use a tool
        observation: Tool result or error message
        timestamp: When this step was created
        thought_tokens: Tokens used for the thought
        action_latency_ms: Time taken to execute the tool (if any)
    """

    iteration: int
    thought: str
    action: ToolCall | None = None
    observation: str | None = None
    timestamp: datetime = field(default_factory=datetime.now)
    thought_tokens: int = 0
    action_latency_ms: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "iteration": self.iteration,
            "thought": self.thought,
            "action": self.action.to_dict() if self.action else None,
            "observation": self.observation,
            "timestamp": self.timestamp.isoformat(),
            "thought_tokens": self.thought_tokens,
            "action_latency_ms": self.action_latency_ms,
        }


@dataclass
class AgentState:
    """
    Complete state of agent execution.

    This is the central state object passed through the ReAct loop.
    It accumulates reasoning steps and tracks execution metadata.

    Design: Mutable container with immutable step history.
    Steps are append-only to maintain audit trail.

    Attributes:
        trace_id: Unique identifier for this execution
        query: Original user query
        steps: List of completed reasoning steps
        current_iteration: Current iteration number
        final_answer: Final answer when agent completes
        termination_reason: Why the agent stopped
        start_time: When execution started
        total_tokens: Total tokens used across all iterations
        errors: List of error messages encountered
    """

    # Identity
    trace_id: str
    query: str

    # Execution history (append-only)
    steps: list[ReasoningStep] = field(default_factory=list)
    current_iteration: int = 0

    # Result
    final_answer: str | None = None
    termination_reason: TerminationReason | None = None

    # Metadata
    start_time: datetime = field(default_factory=datetime.now)
    total_tokens: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def is_terminal(self) -> bool:
        """Check if agent has reached a terminal state."""
        return self.termination_reason is not None

    @property
    def elapsed_seconds(self) -> float:
        """Calculate elapsed time since start."""
        return (datetime.now() - self.start_time).total_seconds()

    @property
    def last_observation(self) -> str | None:
        """Get the most recent observation, if any."""
        if self.steps and self.steps[-1].observation:
            return self.steps[-1].observation
        return None

    @classmethod
    def initial(cls, query: str) -> "AgentState":
        """
        Factory method for creating initial state.

        Use this instead of __init__ to ensure proper initialization.

        Args:
            query: The user's original query

        Returns:
            Fresh AgentState ready for execution
        """
        return cls(
            trace_id=str(uuid.uuid4()),
            query=query,
        )

    def add_step(self, step: ReasoningStep) -> None:
        """
        Add a completed reasoning step to history.

        This is the only way to modify step history,
        enforcing append-only semantics.

        Args:
            step: Completed reasoning step
        """
        self.steps.append(step)
        self.current_iteration = step.iteration + 1
        self.total_tokens += step.thought_tokens

    def add_error(self, error: str) -> None:
        """Record an error that occurred during execution."""
        self.errors.append(error)

    def finalize(
        self,
        answer: str | None,
        reason: TerminationReason,
    ) -> None:
        """
        Mark the agent as terminated.

        Args:
            answer: Final answer (may be None if error termination)
            reason: Why the agent stopped
        """
        self.final_answer = answer
        self.termination_reason = reason

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "trace_id": self.trace_id,
            "query": self.query,
            "steps": [step.to_dict() for step in self.steps],
            "current_iteration": self.current_iteration,
            "final_answer": self.final_answer,
            "termination_reason": (
                self.termination_reason.value if self.termination_reason else None
            ),
            "start_time": self.start_time.isoformat(),
            "total_tokens": self.total_tokens,
            "errors": self.errors,
            "elapsed_seconds": self.elapsed_seconds,
        }

    def get_history_for_prompt(self) -> list[dict[str, Any]]:
        """
        Format step history for inclusion in LLM prompt.

        Returns a list of dictionaries suitable for prompt templates.
        """
        history = []
        for step in self.steps:
            entry = {"thought": step.thought}
            if step.action:
                entry["action"] = step.action.to_dict()
                entry["observation"] = step.observation
            history.append(entry)
        return history


@dataclass
class StopConditions:
    """
    Configuration for loop termination conditions.

    These are hard limits that prevent runaway agents.
    When any condition is exceeded, the agent is forced to stop.

    Attributes:
        max_iterations: Maximum reasoning steps allowed
        max_time_seconds: Maximum total execution time
        max_tokens: Maximum tokens across all iterations
        max_consecutive_errors: Errors before giving up
    """

    max_iterations: int = 10
    max_time_seconds: float = 120.0
    max_tokens: int = 50000
    max_consecutive_errors: int = 3


class TerminationChecker:
    """
    Evaluates stop conditions after each iteration.

    Separating termination logic into its own class:
    1. Makes conditions configurable
    2. Enables testing termination in isolation
    3. Keeps the main loop clean
    """

    def __init__(self, conditions: StopConditions):
        self.conditions = conditions
        self.consecutive_errors = 0

    def check(self, state: AgentState) -> TerminationReason | None:
        """
        Check if any termination condition is met.

        Args:
            state: Current agent state

        Returns:
            TerminationReason if agent should stop, None to continue
        """
        # Check iteration limit
        if state.current_iteration >= self.conditions.max_iterations:
            return TerminationReason.MAX_ITERATIONS

        # Check time limit
        if state.elapsed_seconds >= self.conditions.max_time_seconds:
            return TerminationReason.MAX_TIME

        # Check token budget
        if state.total_tokens >= self.conditions.max_tokens:
            return TerminationReason.MAX_TOKENS

        # Check error threshold
        if self.consecutive_errors >= self.conditions.max_consecutive_errors:
            return TerminationReason.ERROR

        return None

    def record_error(self) -> None:
        """Record that an error occurred (for consecutive error tracking)."""
        self.consecutive_errors += 1

    def clear_errors(self) -> None:
        """Clear consecutive error count (on successful step)."""
        self.consecutive_errors = 0
