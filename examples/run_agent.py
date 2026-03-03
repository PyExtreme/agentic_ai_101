#!/usr/bin/env python3
"""
Example script demonstrating the ReAct agent.

Run with:
    python examples/run_agent.py

Or with a custom query:
    python examples/run_agent.py "What is Apple's current stock price?"

Make sure to set your API key:
    export REACT_AGENT_LLM_API_KEY=your-key-here
"""

import asyncio
import sys
from pathlib import Path

# Add src to path for development
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown

from reasoning_agent import ReActAgent


console = Console()


async def main(query: str | None = None) -> None:
    """Run the agent with a query."""

    # Default query if none provided
    if query is None:
        query = (
            "Compare Nvidia's current stock price vs its 52-week high "
            "and explain the reason for the gap."
        )

    console.print(Panel(f"[bold blue]Query:[/] {query}", title="ReAct Agent"))

    # Create and run agent
    agent = ReActAgent()

    console.print("\n[yellow]Starting agent...[/]\n")

    try:
        result = await agent.run(query)

        # Print results
        console.print(Panel(
            Markdown(result.answer or "No answer generated"),
            title="[green]Final Answer[/]",
            border_style="green",
        ))

        console.print(f"\n[dim]Execution time: {result.execution_time_seconds:.2f}s[/]")
        console.print(f"[dim]Iterations: {result.state.current_iteration}[/]")
        console.print(f"[dim]Total tokens: {result.state.total_tokens}[/]")

        # Optionally print full trace
        if "--trace" in sys.argv:
            console.print("\n")
            console.print(Panel(result.trace, title="Reasoning Trace"))

        # Optionally print full report
        if "--report" in sys.argv:
            console.print("\n")
            console.print(Panel(Markdown(result.report), title="Research Report"))

    except Exception as e:
        console.print(f"[red]Error:[/] {e}")
        raise


if __name__ == "__main__":
    # Get query from command line if provided
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    query = " ".join(args) if args else None

    asyncio.run(main(query))
