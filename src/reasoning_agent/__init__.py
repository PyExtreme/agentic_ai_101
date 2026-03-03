"""
ReAct Reasoning Agent - Production Implementation

A modular, production-grade implementation of the ReAct (Reasoning + Acting)
pattern for AI agents that use tools to answer complex queries.

Example:
    >>> from reasoning_agent import ReActAgent
    >>> agent = ReActAgent()
    >>> result = await agent.run("What is Nvidia's current stock price?")
    >>> print(result.final_answer)
"""

from reasoning_agent.core.agent import ReActAgent
from reasoning_agent.core.state import AgentState, ReasoningStep, TerminationReason
from reasoning_agent.tools.base import BaseTool, ToolInput, ToolOutput
from reasoning_agent.tools.registry import ToolRegistry

__version__ = "0.1.0"
__all__ = [
    "ReActAgent",
    "AgentState",
    "ReasoningStep",
    "TerminationReason",
    "BaseTool",
    "ToolInput",
    "ToolOutput",
    "ToolRegistry",
]
