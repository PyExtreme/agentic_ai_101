"""
Research report generator.

Creates structured markdown reports from agent execution.
Reports are designed to be:
1. Professional and readable
2. Include proper citations
3. Show methodology (tools used)
4. Acknowledge limitations

This is what you'd deliver to stakeholders - a polished
summary of the agent's findings.
"""

from datetime import datetime

from reasoning_agent.core.state import AgentState


class ReportGenerator:
    """
    Generates structured research reports from agent results.

    The report includes:
    - Executive summary (the answer)
    - Methodology (tools used)
    - Detailed findings
    - Sources/citations
    - Limitations
    """

    def generate(self, state: AgentState) -> str:
        """
        Generate a complete research report.

        Args:
            state: Completed agent state

        Returns:
            Formatted markdown report
        """
        sections = [
            self._generate_header(state),
            self._generate_summary(state),
            self._generate_methodology(state),
            self._generate_findings(state),
            self._generate_sources(state),
            self._generate_limitations(state),
            self._generate_footer(state),
        ]

        return "\n\n".join(section for section in sections if section)

    def _generate_header(self, state: AgentState) -> str:
        """Generate report header."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        return f"""# Research Report

**Query:** {state.query}

**Generated:** {timestamp}

---"""

    def _generate_summary(self, state: AgentState) -> str:
        """Generate executive summary."""
        if not state.final_answer:
            return """## Executive Summary

*Unable to generate a complete answer for this query.*"""

        return f"""## Executive Summary

{state.final_answer}"""

    def _generate_methodology(self, state: AgentState) -> str:
        """Generate methodology section."""
        if not state.steps:
            return ""

        # Collect unique tools used
        tools_used = set()
        for step in state.steps:
            if step.action:
                tools_used.add(step.action.tool)

        if not tools_used:
            return ""

        tool_descriptions = {
            "web_search": "Web search for current information and news",
            "finance_data": "Financial data API for stock prices and metrics",
            "calculator": "Mathematical computation for accurate calculations",
        }

        tool_list = "\n".join(
            f"- **{tool}**: {tool_descriptions.get(tool, 'Custom tool')}"
            for tool in sorted(tools_used)
        )

        return f"""## Methodology

This report was generated using an AI research agent that:
1. Analyzed the query to determine information needs
2. Used specialized tools to gather accurate data
3. Synthesized findings into a coherent response

### Tools Used

{tool_list}

### Reasoning Steps

The agent performed **{state.current_iteration}** reasoning iterations to gather and verify information."""

    def _generate_findings(self, state: AgentState) -> str:
        """Generate detailed findings section."""
        if not state.steps:
            return ""

        # Extract key observations
        observations = []
        for step in state.steps:
            if step.observation and step.action:
                # Try to parse as JSON for structured display
                import json

                try:
                    data = json.loads(step.observation)
                    if isinstance(data, dict):
                        observations.append(
                            {
                                "tool": step.action.tool,
                                "data": data,
                            }
                        )
                except (json.JSONDecodeError, TypeError):
                    observations.append(
                        {
                            "tool": step.action.tool,
                            "data": step.observation[:500],
                        }
                    )

        if not observations:
            return ""

        lines = ["## Key Findings", ""]

        for i, obs in enumerate(observations, 1):
            lines.append(f"### Finding {i}: {obs['tool']}")
            lines.append("")

            if isinstance(obs["data"], dict):
                for key, value in list(obs["data"].items())[:10]:
                    if value is not None:
                        lines.append(f"- **{key}:** {value}")
            else:
                lines.append(str(obs["data"]))

            lines.append("")

        return "\n".join(lines)

    def _generate_sources(self, state: AgentState) -> str:
        """Generate sources/citations section."""
        # Extract URLs from web search results
        urls = []
        for step in state.steps:
            if step.observation and step.action:
                if step.action.tool == "web_search":
                    import json

                    try:
                        data = json.loads(step.observation)
                        if isinstance(data, dict) and "results" in data:
                            for result in data["results"][:5]:
                                if "url" in result and "title" in result:
                                    urls.append(
                                        {
                                            "title": result["title"],
                                            "url": result["url"],
                                        }
                                    )
                    except (json.JSONDecodeError, TypeError):
                        pass

        if not urls:
            return ""

        source_list = "\n".join(
            f"{i}. [{src['title']}]({src['url']})" for i, src in enumerate(urls, 1)
        )

        return f"""## Sources

{source_list}"""

    def _generate_limitations(self, state: AgentState) -> str:
        """Generate limitations section."""
        limitations = []

        # Check for errors
        if state.errors:
            limitations.append(
                "Some tool calls encountered errors, which may have affected completeness"
            )

        # Check for forced termination
        if state.termination_reason and state.termination_reason.value in [
            "max_iterations",
            "max_time",
            "max_tokens",
        ]:
            limitations.append(
                "The analysis was limited by resource constraints and may not be exhaustive"
            )

        # Standard limitations
        limitations.extend(
            [
                "Real-time data may have changed since this report was generated",
                "Web search results depend on available online sources",
                "Financial data is provided for informational purposes only",
            ]
        )

        limitation_list = "\n".join(f"- {lim}" for lim in limitations)

        return f"""## Limitations

{limitation_list}"""

    def _generate_footer(self, state: AgentState) -> str:
        """Generate report footer."""
        return f"""---

*Report ID: {state.trace_id}*
*Execution time: {state.elapsed_seconds:.2f}s*
*Total tokens used: {state.total_tokens}*

*Generated by ReAct Research Agent*"""
