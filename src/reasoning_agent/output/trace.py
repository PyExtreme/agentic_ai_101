"""
Reasoning trace formatter for debugging and observability.

Creates human-readable traces of agent reasoning that show:
- Every thought the agent had
- Every tool it called and why
- Every observation it received
- Timing and token usage

This is essential for:
1. Debugging agent behavior
2. Understanding why the agent made certain decisions
3. Identifying where hallucinations might occur
4. Optimizing agent performance
"""

from reasoning_agent.core.state import AgentState, ReasoningStep


class TraceFormatter:
    """
    Formats agent reasoning traces for human consumption.

    Produces a detailed, timestamped trace of all agent
    reasoning steps.
    """

    def format(self, state: AgentState) -> str:
        """
        Format a complete reasoning trace.

        Args:
            state: Completed agent state

        Returns:
            Formatted markdown trace
        """
        lines = [
            self._format_header(state),
            "",
            self._format_query(state),
            "",
            self._format_steps(state),
            "",
            self._format_result(state),
            "",
            self._format_summary(state),
        ]

        return "\n".join(lines)

    def _format_header(self, state: AgentState) -> str:
        """Format trace header with metadata."""
        border = "=" * 70
        return f"""{border}
                    REASONING TRACE
{border}
Trace ID: {state.trace_id}
Started:  {state.start_time.isoformat()}
Duration: {state.elapsed_seconds:.2f}s
{border}"""

    def _format_query(self, state: AgentState) -> str:
        """Format the original query."""
        return f"""## Query

{state.query}"""

    def _format_steps(self, state: AgentState) -> str:
        """Format all reasoning steps."""
        if not state.steps:
            return "## Steps\n\nNo reasoning steps recorded."

        lines = ["## Reasoning Steps", ""]

        for step in state.steps:
            lines.append(self._format_step(step))
            lines.append("")

        return "\n".join(lines)

    def _format_step(self, step: ReasoningStep) -> str:
        """Format a single reasoning step."""
        border = "-" * 70
        timestamp = step.timestamp.strftime("%H:%M:%S.%f")[:-3]

        lines = [
            f"{border}",
            f"### Iteration {step.iteration + 1} [{timestamp}]",
            "",
            "**THOUGHT:**",
            self._indent(step.thought),
            "",
        ]

        if step.action:
            import json

            action_json = json.dumps(step.action.to_dict(), indent=2)
            lines.extend(
                [
                    f"**ACTION:** `{step.action.tool}`",
                    "```json",
                    action_json,
                    "```",
                    "",
                ]
            )

        if step.observation:
            # Truncate long observations for readability
            obs = step.observation
            if len(obs) > 1000:
                obs = obs[:1000] + "\n... [truncated]"

            lines.extend(
                [
                    "**OBSERVATION:**",
                    "```",
                    obs,
                    "```",
                    "",
                ]
            )

        # Add metrics
        metrics = []
        if step.thought_tokens:
            metrics.append(f"Tokens: {step.thought_tokens}")
        if step.action_latency_ms:
            metrics.append(f"Action latency: {step.action_latency_ms}ms")

        if metrics:
            lines.append(f"*{' | '.join(metrics)}*")

        return "\n".join(lines)

    def _format_result(self, state: AgentState) -> str:
        """Format the final result."""
        lines = ["## Result", ""]

        if state.final_answer:
            lines.extend(
                [
                    f"**Status:** {state.termination_reason.value if state.termination_reason else 'Unknown'}",
                    "",
                    "**Final Answer:**",
                    "",
                    state.final_answer,
                ]
            )
        else:
            lines.append("**Status:** No answer generated")

        if state.errors:
            lines.extend(
                [
                    "",
                    "**Errors encountered:**",
                ]
            )
            for error in state.errors:
                lines.append(f"- {error}")

        return "\n".join(lines)

    def _format_summary(self, state: AgentState) -> str:
        """Format execution summary."""
        border = "=" * 70

        # Collect tools used
        tools_used: dict[str, int] = {}
        for step in state.steps:
            if step.action:
                tool = step.action.tool
                tools_used[tool] = tools_used.get(tool, 0) + 1

        tools_summary = ", ".join(
            f"{tool} ({count}x)" for tool, count in tools_used.items()
        )

        return f"""{border}
## Summary
{border}
- **Total Iterations:** {state.current_iteration}
- **Total Tokens:** {state.total_tokens}
- **Execution Time:** {state.elapsed_seconds:.2f}s
- **Tools Used:** {tools_summary or 'None'}
- **Termination:** {state.termination_reason.value if state.termination_reason else 'Unknown'}
{border}"""

    def _indent(self, text: str, spaces: int = 0) -> str:
        """Indent text for readability."""
        prefix = " " * spaces
        return "\n".join(prefix + line for line in text.split("\n"))


def format_step_compact(step: ReasoningStep) -> str:
    """
    Format a step in compact single-line format.

    Useful for logging or progress display.
    """
    action_str = f" -> {step.action.tool}()" if step.action else ""
    obs_len = len(step.observation) if step.observation else 0

    return f"[{step.iteration + 1}] Thought ({step.thought_tokens} tok){action_str} [{obs_len} chars]"
