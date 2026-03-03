"""
Main ReAct Agent class - the public interface.

This module ties everything together and provides a clean API for users.
It handles:
- Dependency injection and wiring
- Configuration loading
- Output generation
- High-level orchestration

Design philosophy:
- Simple API: agent.run(query) returns a result
- Sensible defaults: Works out of the box
- Configurable: Every aspect can be customized
- Observable: Full access to reasoning traces
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from reasoning_agent.config.settings import Settings, get_settings
from reasoning_agent.core.loop import ReActLoop
from reasoning_agent.core.state import AgentState, StopConditions
from reasoning_agent.llm.client import LLMClient
from reasoning_agent.output.report import ReportGenerator
from reasoning_agent.output.trace import TraceFormatter
from reasoning_agent.tools.registry import ToolRegistry, create_default_registry
from reasoning_agent.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)


@dataclass
class AgentResult:
    """
    Result of an agent run.

    Contains both the answer and full execution details
    for debugging and observability.

    Attributes:
        answer: The final answer (may be None if error)
        success: Whether the agent completed successfully
        state: Full agent state with reasoning trace
        report: Formatted markdown report
        trace: Formatted reasoning trace
        execution_time_seconds: Total execution time
    """

    answer: str | None
    success: bool
    state: AgentState
    report: str
    trace: str
    execution_time_seconds: float

    def __str__(self) -> str:
        """Return the answer for easy printing."""
        return self.answer or "No answer generated"


class ReActAgent:
    """
    Production ReAct agent for research queries.

    This is the main class you interact with. It orchestrates:
    - LLM calls for reasoning
    - Tool execution for grounding
    - Output formatting

    Basic usage:
        agent = ReActAgent()
        result = await agent.run("What is the current price of NVDA?")
        print(result.answer)

    Advanced usage:
        # Custom configuration
        settings = Settings(
            llm_model="claude-opus-4-20250514",
            max_iterations=15,
        )

        # Custom tool registry
        registry = ToolRegistry()
        registry.register(MyCustomTool())

        agent = ReActAgent(settings=settings, tool_registry=registry)
        result = await agent.run(query)

        # Access full trace
        print(result.trace)

        # Access structured state
        for step in result.state.steps:
            print(f"Thought: {step.thought}")
            if step.action:
                print(f"Action: {step.action.tool}")
    """

    def __init__(
        self,
        settings: Settings | None = None,
        tool_registry: ToolRegistry | None = None,
        llm_client: LLMClient | None = None,
    ):
        """
        Initialize the ReAct agent.

        All parameters are optional - sensible defaults are used.

        Args:
            settings: Configuration settings. Loads from environment if None.
            tool_registry: Custom tool registry. Uses default tools if None.
            llm_client: Custom LLM client. Creates from settings if None.
        """
        # Setup logging on first agent instantiation
        setup_logging()

        self.settings = settings or get_settings()
        self.tool_registry = tool_registry or create_default_registry()
        self.llm_client = llm_client or LLMClient(self.settings)

        # Create stop conditions from settings
        self.stop_conditions = StopConditions(
            max_iterations=self.settings.max_iterations,
            max_time_seconds=self.settings.max_time_seconds,
            max_tokens=self.settings.max_tokens,
        )

        # Create the loop
        self.loop = ReActLoop(
            llm_client=self.llm_client,
            tool_registry=self.tool_registry,
            stop_conditions=self.stop_conditions,
        )

        # Output formatters
        self.report_generator = ReportGenerator()
        self.trace_formatter = TraceFormatter()

        logger.info(
            "agent_initialized",
            llm_provider=self.settings.llm_provider,
            llm_model=self.settings.llm_model,
            tools=self.tool_registry.get_tool_names(),
            max_iterations=self.settings.max_iterations,
        )

    async def run(self, query: str) -> AgentResult:
        """
        Run the agent on a query.

        This is the main method you'll use. It:
        1. Executes the ReAct loop
        2. Generates formatted output
        3. Returns a structured result

        Args:
            query: The research question to answer

        Returns:
            AgentResult with answer, state, and formatted outputs
        """
        start_time = datetime.now()

        logger.info("agent_run_started", query=query)

        # Execute the ReAct loop
        state = await self.loop.run(query)

        # Calculate execution time
        execution_time = (datetime.now() - start_time).total_seconds()

        # Generate formatted outputs
        report = self.report_generator.generate(state)
        trace = self.trace_formatter.format(state)

        # Save trace if configured
        if self.settings.save_traces:
            self._save_trace(state, trace)

        # Determine success
        success = state.final_answer is not None and not state.errors

        result = AgentResult(
            answer=state.final_answer,
            success=success,
            state=state,
            report=report,
            trace=trace,
            execution_time_seconds=execution_time,
        )

        logger.info(
            "agent_run_completed",
            success=success,
            execution_time_seconds=execution_time,
            iterations=state.current_iteration,
            total_tokens=state.total_tokens,
        )

        return result

    def _save_trace(self, state: AgentState, trace: str) -> None:
        """Save reasoning trace to file for debugging."""
        try:
            import json

            trace_dir = self.settings.trace_output_dir
            trace_dir.mkdir(parents=True, exist_ok=True)

            # Save JSON state
            json_path = trace_dir / f"{state.trace_id}.json"
            with open(json_path, "w") as f:
                json.dump(state.to_dict(), f, indent=2, default=str)

            # Save readable trace
            md_path = trace_dir / f"{state.trace_id}.md"
            with open(md_path, "w") as f:
                f.write(trace)

            logger.debug("trace_saved", path=str(trace_dir / state.trace_id))

        except Exception as e:
            logger.warning("trace_save_failed", error=str(e))

    def register_tool(self, tool: Any) -> None:
        """
        Register an additional tool with the agent.

        Args:
            tool: Tool instance implementing BaseTool
        """
        self.tool_registry.register(tool)
        # Rebuild the loop with new tool
        self.loop = ReActLoop(
            llm_client=self.llm_client,
            tool_registry=self.tool_registry,
            stop_conditions=self.stop_conditions,
        )
        logger.info("tool_registered", tool_name=tool.name)
