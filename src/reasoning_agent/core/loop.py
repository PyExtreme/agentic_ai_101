"""
ReAct loop implementation.

This is the heart of the agent - the orchestration of:
Thought → Action → Observation → Repeat

Design decisions:
1. Clean separation between loop logic and LLM/tool execution
2. Full observability via state transitions
3. Configurable stop conditions
4. Error recovery at every step
5. Force final answer when limits reached
"""

from datetime import datetime
from typing import Any

from reasoning_agent.core.parser import (
    OutputParser,
    ParsedOutput,
    ParseError,
)
from reasoning_agent.core.state import (
    AgentState,
    ReasoningStep,
    StopConditions,
    TerminationChecker,
    TerminationReason,
    ToolCall,
)
from reasoning_agent.llm.client import LLMClient, LLMResponse
from reasoning_agent.llm.prompts import PromptBuilder
from reasoning_agent.tools.registry import ToolRegistry
from reasoning_agent.utils.logging import get_logger, LogContext

logger = get_logger(__name__)


class ReActLoop:
    """
    Orchestrates the ReAct reasoning loop.

    The loop follows this pattern:
    1. Generate thought via LLM
    2. Parse output for action or final answer
    3. If action: execute tool, add observation
    4. Check stop conditions
    5. Repeat until done

    Attributes:
        llm_client: Client for LLM calls
        tool_registry: Registry of available tools
        prompt_builder: Builds prompts for LLM
        parser: Parses LLM output
        stop_conditions: When to terminate
    """

    def __init__(
        self,
        llm_client: LLMClient,
        tool_registry: ToolRegistry,
        stop_conditions: StopConditions | None = None,
    ):
        """
        Initialize the ReAct loop.

        Args:
            llm_client: LLM client for generating thoughts
            tool_registry: Registry of available tools
            stop_conditions: Termination conditions
        """
        self.llm_client = llm_client
        self.tool_registry = tool_registry
        self.stop_conditions = stop_conditions or StopConditions()

        # Create prompt builder with tool schemas
        self.prompt_builder = PromptBuilder(tool_registry.get_schemas())

        # Create parser with known tool names
        self.parser = OutputParser(tool_registry.get_tool_names())

        # Termination checker
        self.termination_checker = TerminationChecker(self.stop_conditions)

    async def run(self, query: str) -> AgentState:
        """
        Execute the ReAct loop for a query.

        This is the main entry point. It manages the full lifecycle:
        1. Initialize state
        2. Loop through reasoning steps
        3. Handle errors gracefully
        4. Return final state

        Args:
            query: The user's query to answer

        Returns:
            Final AgentState with answer or error
        """
        state = AgentState.initial(query)

        logger.info(
            "react_loop_started",
            trace_id=state.trace_id,
            query=query,
        )

        with LogContext(trace_id=state.trace_id):
            try:
                state = await self._run_loop(state)
            except Exception as e:
                logger.error("react_loop_error", error=str(e))
                state.add_error(str(e))
                state.finalize(None, TerminationReason.ERROR)

        logger.info(
            "react_loop_completed",
            trace_id=state.trace_id,
            iterations=state.current_iteration,
            termination_reason=state.termination_reason,
            total_tokens=state.total_tokens,
        )

        return state

    async def _run_loop(self, state: AgentState) -> AgentState:
        """
        Internal loop implementation.

        Iterates until:
        - Final answer is generated
        - Stop condition is met
        - Unrecoverable error occurs
        """
        system_prompt = self.prompt_builder.build_system_prompt()

        while not state.is_terminal:
            iteration = state.current_iteration

            logger.info("iteration_started", iteration=iteration)

            # Check stop conditions before each iteration
            termination = self.termination_checker.check(state)
            if termination:
                logger.info("stop_condition_reached", reason=termination)
                state = await self._force_final_answer(state, system_prompt)
                break

            # Generate thought
            try:
                llm_response = await self._generate_thought(state, system_prompt)
                state.total_tokens += llm_response.total_tokens
            except Exception as e:
                logger.error("thought_generation_failed", error=str(e))
                state.add_error(f"LLM error: {str(e)}")
                self.termination_checker.record_error()
                continue

            # Parse output
            try:
                parsed = self.parser.parse(llm_response.content)
                self.termination_checker.clear_errors()
            except ParseError as e:
                logger.warning("parse_error", error=str(e))
                # Add error feedback to state for next iteration
                state.add_error(self.parser.format_parse_error_for_retry(e))
                self.termination_checker.record_error()
                continue

            # Handle final answer
            if parsed.final_answer:
                step = ReasoningStep(
                    iteration=iteration,
                    thought=parsed.thought,
                    action=None,
                    observation=None,
                    timestamp=datetime.now(),
                    thought_tokens=llm_response.output_tokens,
                )
                state.add_step(step)
                state.finalize(parsed.final_answer, TerminationReason.COMPLETED)
                logger.info("final_answer_generated", iteration=iteration)
                break

            # Execute action
            if parsed.action:
                observation, action_latency = await self._execute_action(parsed.action)

                step = ReasoningStep(
                    iteration=iteration,
                    thought=parsed.thought,
                    action=parsed.action,
                    observation=observation,
                    timestamp=datetime.now(),
                    thought_tokens=llm_response.output_tokens,
                    action_latency_ms=action_latency,
                )
                state.add_step(step)
                logger.info(
                    "action_executed",
                    iteration=iteration,
                    tool=parsed.action.tool,
                    latency_ms=action_latency,
                )
            else:
                # Thought only (no action, no final answer)
                # This shouldn't happen often, but handle gracefully
                step = ReasoningStep(
                    iteration=iteration,
                    thought=parsed.thought,
                    timestamp=datetime.now(),
                    thought_tokens=llm_response.output_tokens,
                )
                state.add_step(step)
                logger.warning("thought_only_step", iteration=iteration)

        return state

    async def _generate_thought(
        self,
        state: AgentState,
        system_prompt: str,
    ) -> LLMResponse:
        """
        Generate the next thought using LLM.

        Args:
            state: Current agent state
            system_prompt: System instructions

        Returns:
            LLM response with generated thought
        """
        # Build history for prompt
        history = state.get_history_for_prompt()

        # Include any errors from previous iteration
        user_prompt = self.prompt_builder.build_user_prompt(
            query=state.query,
            history=history,
        )

        # Add error context if present
        if state.errors:
            user_prompt += f"\n\nPrevious error: {state.errors[-1]}"

        return await self.llm_client.complete(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )

    async def _execute_action(self, action: ToolCall) -> tuple[str, int]:
        """
        Execute a tool action and return observation.

        Args:
            action: The tool call to execute

        Returns:
            Tuple of (observation string, latency in ms)
        """
        start = datetime.now()

        result = await self.tool_registry.execute(action)

        latency_ms = int((datetime.now() - start).total_seconds() * 1000)
        observation = result.to_observation()

        return observation, latency_ms

    async def _force_final_answer(
        self,
        state: AgentState,
        system_prompt: str,
    ) -> AgentState:
        """
        Force the LLM to generate a final answer.

        Called when stop conditions are reached but no answer yet.

        Args:
            state: Current state with accumulated observations
            system_prompt: System instructions

        Returns:
            Updated state with forced final answer
        """
        logger.info("forcing_final_answer", iteration=state.current_iteration)

        history = state.get_history_for_prompt()
        user_prompt = self.prompt_builder.build_force_final_answer_prompt(
            query=state.query,
            history=history,
        )

        try:
            response = await self.llm_client.complete(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
            state.total_tokens += response.total_tokens

            parsed = self.parser.parse(response.content)

            step = ReasoningStep(
                iteration=state.current_iteration,
                thought=parsed.thought,
                timestamp=datetime.now(),
                thought_tokens=response.output_tokens,
            )
            state.add_step(step)

            answer = parsed.final_answer or parsed.thought
            state.finalize(answer, TerminationReason.MAX_ITERATIONS)

        except Exception as e:
            logger.error("force_final_answer_failed", error=str(e))
            # Use accumulated observations as fallback answer
            if state.steps:
                observations = [
                    step.observation
                    for step in state.steps
                    if step.observation
                ]
                fallback = (
                    f"I was unable to complete the analysis. "
                    f"Here's what I found:\n\n"
                    + "\n".join(observations[:3])
                )
                state.finalize(fallback, TerminationReason.ERROR)
            else:
                state.finalize(
                    "I was unable to answer the query within the allowed iterations.",
                    TerminationReason.ERROR,
                )

        return state
