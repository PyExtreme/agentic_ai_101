# ReAct Research Agent

A production-grade implementation of the **ReAct (Reasoning + Acting)** pattern for AI agents that don't guess - they verify.

## Overview

This project implements a reasoning agent that:
- **Thinks** step-by-step about what information it needs
- **Acts** by calling tools to retrieve ground truth
- **Observes** results and integrates them into reasoning
- **Repeats** until it can confidently answer

## Quick Start

```bash
# Install dependencies
pip install -e ".[dev]"

# Set your API key
export REACT_AGENT_LLM_API_KEY=your-key-here

# Run the agent
python examples/run_agent.py "What is Nvidia's current stock price?"
```

## Project Structure

```
reasoning_agent/
├── src/reasoning_agent/
│   ├── core/           # Agent logic (state, loop, parser)
│   ├── tools/          # Tool implementations
│   ├── llm/            # LLM client and prompts
│   ├── output/         # Report and trace formatters
│   ├── config/         # Settings management
│   └── utils/          # Logging, retry utilities
├── tests/              # Unit and integration tests
├── notebooks/          # Educational Jupyter notebook
├── docs/               # Architecture and analysis
└── examples/           # Usage examples
```

## Features

- **Multiple Tools**: Web search, finance data, calculator
- **Pydantic Validation**: Type-safe tool inputs/outputs
- **Full Observability**: Complete reasoning traces
- **Error Recovery**: Graceful handling of failures
- **Structured Output**: Markdown reports with citations

## Documentation

- [Architecture Guide](docs/01_ARCHITECTURE.md) - Theory and system design
- [Deep Analysis](docs/02_DEEP_ANALYSIS.md) - Weaknesses, scaling, extensions
- [Tutorial Notebook](notebooks/react_agent_tutorial.ipynb) - Interactive learning

## Usage

### Basic Usage

```python
import asyncio
from reasoning_agent import ReActAgent

async def main():
    agent = ReActAgent()
    result = await agent.run(
        "Compare Nvidia's current stock price vs its 52-week high"
    )
    print(result.answer)
    print(result.trace)

asyncio.run(main())
```

### Custom Tools

```python
from reasoning_agent.tools.base import BaseTool, ToolInput, ToolOutput

class MyToolInput(ToolInput):
    query: str

class MyTool(BaseTool[MyToolInput]):
    @property
    def name(self) -> str:
        return "my_tool"

    @property
    def description(self) -> str:
        return "Does something useful"

    @property
    def input_schema(self) -> type[MyToolInput]:
        return MyToolInput

    async def execute(self, input_data: MyToolInput) -> ToolOutput:
        return ToolOutput(success=True, data={"result": "..."})

# Register with agent
agent.register_tool(MyTool())
```

## Configuration

Configuration via environment variables or `.env` file:

```bash
REACT_AGENT_LLM_PROVIDER=anthropic
REACT_AGENT_LLM_MODEL=claude-sonnet-4-20250514
REACT_AGENT_LLM_API_KEY=your-key
REACT_AGENT_MAX_ITERATIONS=10
```

## Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src/reasoning_agent

# Run specific test file
pytest tests/unit/test_parser.py -v
```

## Why ReAct?

Traditional LLM prompting fails for factual queries because:
1. Models hallucinate data (especially numbers, prices, dates)
2. Knowledge has a cutoff date
3. No access to real-time information
4. Arithmetic errors are common

ReAct solves this by **grounding** the LLM's reasoning in tool outputs.

## License

MIT
