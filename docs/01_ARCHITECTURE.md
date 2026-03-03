# ReAct Agent Architecture: A Production Implementation Guide

## Table of Contents
1. [Theory: The ReAct Pattern](#part-1-theory-the-react-pattern)
2. [Production Architecture](#part-2-production-architecture)
3. [Implementation Deep Dive](#implementation-deep-dive)

---

# PART 1: THEORY — THE ReAct PATTERN

## 1.1 What is the ReAct Pattern?

**ReAct (Reasoning + Acting)** is an agent architecture paradigm introduced by Yao et al. (2022) that interleaves chain-of-thought reasoning with action execution. Unlike pure reasoning (chain-of-thought) or pure acting (tool use), ReAct forces the model to:

1. **Think** about what it knows and what it needs
2. **Act** by calling external tools to gather information
3. **Observe** the results and integrate them into its reasoning
4. **Repeat** until sufficient information exists to answer

### The Core Insight

LLMs are **reasoning engines**, not **knowledge databases**. ReAct leverages this by:
- Using the LLM for **what it's good at**: logical inference, synthesis, planning
- Using tools for **what LLMs are bad at**: real-time data, precise calculations, ground truth retrieval

```
┌─────────────────────────────────────────────────────────────────┐
│                        ReAct Loop                                │
│                                                                  │
│   ┌──────────┐    ┌──────────┐    ┌─────────────┐               │
│   │  THOUGHT │───▶│  ACTION  │───▶│ OBSERVATION │               │
│   │ (Reason) │    │ (Tool)   │    │  (Result)   │               │
│   └──────────┘    └──────────┘    └─────────────┘               │
│        ▲                                   │                     │
│        │                                   │                     │
│        └───────────────────────────────────┘                     │
│                    (Loop until done)                             │
│                                                                  │
│   ┌──────────────┐                                              │
│   │ FINAL ANSWER │◀── When reasoning concludes                  │
│   └──────────────┘                                              │
└─────────────────────────────────────────────────────────────────┘
```

---

## 1.2 Why Naive LLM Prompting Fails

### The Hallucination Problem

Consider the query: *"What is Nvidia's current stock price?"*

**Naive Prompting Response:**
```
Nvidia's stock price is $485.50.  # WRONG - This is hallucinated
```

The LLM:
- Has a knowledge cutoff date
- Cannot access real-time data
- Will **confidently fabricate** plausible-sounding numbers
- Has no mechanism to express uncertainty about factual queries

### Why This Happens

1. **Training Objective**: LLMs are trained to predict the next token, not to be accurate
2. **Sycophancy**: Models prefer generating confident responses over admitting ignorance
3. **Distributional Mimicry**: Numbers in training data create statistical patterns the model samples from
4. **No Grounding**: No connection between generated tokens and external reality

### The Failure Modes

| Query Type | Naive LLM Failure | ReAct Solution |
|------------|-------------------|----------------|
| Real-time data | Hallucinates outdated/fake data | Tool fetches current data |
| Calculations | Arithmetic errors (especially multi-step) | Calculator tool |
| Multi-fact synthesis | Compounds errors across facts | Verify each fact via tools |
| Source attribution | Fabricates citations | Search and cite real sources |

---

## 1.3 Thought → Action → Observation Loop Mechanics

### The Loop Structure

Each iteration consists of three atomic units:

#### THOUGHT (Reasoning Step)
```
Thought: I need to find Nvidia's current stock price. I don't have access to
real-time market data, so I should use the finance tool to retrieve this
information. I'll query for NVDA (Nvidia's ticker symbol).
```

**Purpose:**
- Explicit reasoning trace (interpretable AI)
- Planning what tool to use and why
- Acknowledging knowledge gaps
- State tracking ("I now know X, I still need Y")

#### ACTION (Tool Invocation)
```json
{
  "tool": "finance_data",
  "parameters": {
    "ticker": "NVDA",
    "metrics": ["current_price", "52_week_high"]
  }
}
```

**Purpose:**
- Structured, validated tool call
- Machine-parseable (no ambiguity)
- Schema-enforced parameters
- Auditable execution

#### OBSERVATION (Tool Result Integration)
```
Observation: {"ticker": "NVDA", "current_price": 875.28, "52_week_high": 974.00,
"timestamp": "2024-01-15T14:30:00Z"}
```

**Purpose:**
- Ground truth injection into context
- Timestamped for freshness verification
- Structured for reliable parsing
- Becomes part of reasoning context for next iteration

### Loop Termination

The loop terminates when:
1. **Sufficient Information**: Model generates `Final Answer:` instead of `Thought:`
2. **Max Iterations**: Hard limit prevents infinite loops (typically 5-10)
3. **Error State**: Unrecoverable tool failure
4. **User Abort**: External termination signal

---

## 1.4 State Management Design

### Why State Matters

Unlike stateless LLM calls, agents maintain context across multiple reasoning steps:

```python
@dataclass
class AgentState:
    """Immutable snapshot of agent reasoning at any point in time."""

    # Query tracking
    original_query: str
    current_iteration: int

    # Reasoning trace
    thoughts: list[str]          # All thoughts generated
    actions: list[ToolCall]       # All tool calls made
    observations: list[str]       # All tool results

    # Execution metadata
    start_time: datetime
    token_usage: TokenUsage

    # Termination
    final_answer: str | None
    termination_reason: TerminationReason | None
```

### State Transition Diagram

```
                    ┌───────────────────┐
                    │   INITIAL STATE   │
                    │  query received   │
                    └─────────┬─────────┘
                              │
                              ▼
                    ┌───────────────────┐
                    │    THINKING       │
        ┌──────────▶│  LLM generates    │
        │           │    thought        │
        │           └─────────┬─────────┘
        │                     │
        │                     ▼
        │           ┌───────────────────┐
        │           │   DECISION POINT  │
        │           │ Final Answer or   │
        │           │  Continue?        │
        │           └────────┬──────────┘
        │                    │
        │         ┌──────────┴──────────┐
        │         │                     │
        │         ▼                     ▼
        │  ┌─────────────┐      ┌─────────────────┐
        │  │   ACTING    │      │  FINAL STATE    │
        │  │ Execute tool│      │ Answer ready    │
        │  └──────┬──────┘      └─────────────────┘
        │         │
        │         ▼
        │  ┌─────────────┐
        │  │  OBSERVING  │
        │  │ Process     │
        │  │ tool result │
        │  └──────┬──────┘
        │         │
        └─────────┘
```

### Key Design Principles

1. **Immutability**: Each state transition creates a new state (enables replay/debugging)
2. **Serializability**: State can be persisted to JSON for long-running agents
3. **Observability**: Every state change is logged with timestamp
4. **Recoverability**: State can be restored after crashes

---

## 1.5 Tool Calling via Structured Schemas

### The Problem with Unstructured Tool Calls

```
# Bad: Unstructured tool call
"I'll search for Nvidia stock price"

# Issues:
# - What tool? (web search? finance API?)
# - What parameters? ("Nvidia" vs "NVDA")
# - How to parse the intent?
```

### Structured Tool Calling Solution

```python
class ToolSchema(BaseModel):
    """JSON Schema for tool definition."""

    name: str
    description: str
    parameters: dict[str, ParameterSchema]
    required: list[str]

class ToolCall(BaseModel):
    """Structured tool invocation."""

    tool: str                    # Tool name (must match registry)
    parameters: dict[str, Any]   # Validated against schema

    @validator('parameters')
    def validate_against_schema(cls, v, values):
        # Runtime validation against tool's JSON schema
        ...
```

### Tool Registry Pattern

```python
class ToolRegistry:
    """Central registry for available tools."""

    def __init__(self):
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        self._tools[tool.name] = tool

    def get_schemas_for_llm(self) -> list[dict]:
        """Generate JSON schemas for LLM context."""
        return [tool.to_json_schema() for tool in self._tools.values()]

    def execute(self, call: ToolCall) -> ToolResult:
        """Dispatch and execute a tool call."""
        tool = self._tools.get(call.tool)
        if not tool:
            raise ToolNotFoundError(call.tool)
        return tool.execute(call.parameters)
```

### Why JSON Schema?

1. **LLM Native**: Modern LLMs (GPT-4, Claude) are trained on JSON Schema
2. **Validation**: Automatic parameter validation before execution
3. **Documentation**: Schema IS the documentation
4. **Type Safety**: Prevents type coercion errors

---

## 1.6 Error Handling Philosophy in Agents

### Error Categories

```python
class AgentError(Exception):
    """Base class for agent errors."""
    recoverable: bool = True

class ToolExecutionError(AgentError):
    """Tool failed to execute."""
    # Recoverable: Retry with different parameters

class ToolNotFoundError(AgentError):
    """LLM requested non-existent tool."""
    recoverable = True  # Ask LLM to choose valid tool

class ParseError(AgentError):
    """Failed to parse LLM output."""
    recoverable = True  # Retry with parse instructions

class MaxIterationsError(AgentError):
    """Agent exceeded iteration limit."""
    recoverable = False  # Hard stop

class RateLimitError(AgentError):
    """External API rate limit."""
    recoverable = True  # Exponential backoff
```

### Recovery Strategies

```
┌─────────────────────────────────────────────────────────────────┐
│                    Error Recovery Matrix                         │
├──────────────────────┬─────────────────────────────────────────┤
│ Error Type           │ Recovery Strategy                        │
├──────────────────────┼─────────────────────────────────────────┤
│ Parse Error          │ Inject parse error into context,        │
│                      │ ask LLM to regenerate with format hint  │
├──────────────────────┼─────────────────────────────────────────┤
│ Tool Not Found       │ Inject available tools list,            │
│                      │ ask LLM to select valid tool            │
├──────────────────────┼─────────────────────────────────────────┤
│ Tool Execution Error │ Report error to LLM, let it decide:     │
│                      │ retry, use different tool, or answer    │
├──────────────────────┼─────────────────────────────────────────┤
│ Rate Limit           │ Exponential backoff with jitter,        │
│                      │ max 3 retries                           │
├──────────────────────┼─────────────────────────────────────────┤
│ Max Iterations       │ Force final answer generation with      │
│                      │ available information                   │
└──────────────────────┴─────────────────────────────────────────┘
```

### The "Error as Observation" Pattern

Instead of crashing, inject errors into the reasoning context:

```python
def handle_tool_error(self, error: ToolExecutionError) -> str:
    """Convert error to observation for LLM context."""
    return f"""
Observation: TOOL ERROR - {error.tool_name} failed.
Error: {error.message}
Suggestion: {error.recovery_hint}

You may:
1. Retry with different parameters
2. Use an alternative tool
3. Proceed with available information
"""
```

This allows the LLM to **reason about failures** and adapt.

---

## 1.7 Observability & Reasoning Trace Design

### Why Observability Matters

Agents are **non-deterministic**, **multi-step**, and **opaque by default**. Observability transforms them into auditable systems.

### The Reasoning Trace

```python
@dataclass
class ReasoningTrace:
    """Complete audit log of agent execution."""

    trace_id: str                    # Unique identifier
    query: str                       # Original input
    steps: list[ReasoningStep]       # All T/A/O steps
    final_answer: str | None

    # Metadata
    total_tokens: int
    total_latency_ms: int
    tool_calls_count: int

    # Debugging
    raw_llm_outputs: list[str]       # Unparsed LLM responses
    errors: list[AgentError]

    def to_markdown(self) -> str:
        """Render trace as readable markdown report."""
        ...

@dataclass
class ReasoningStep:
    """Single T→A→O iteration."""

    iteration: int
    thought: str
    action: ToolCall | None          # None if final answer
    observation: str | None

    # Timing
    thought_latency_ms: int
    action_latency_ms: int | None

    # Token tracking
    thought_tokens: int
    observation_tokens: int
```

### Structured Logging

```python
import structlog

logger = structlog.get_logger()

# Every state transition is logged
logger.info(
    "agent.thought_generated",
    trace_id=state.trace_id,
    iteration=state.current_iteration,
    thought=thought,
    token_count=count_tokens(thought),
)

logger.info(
    "agent.tool_called",
    trace_id=state.trace_id,
    tool=action.tool,
    parameters=action.parameters,
    latency_ms=latency,
)
```

### Trace Visualization

```
═══════════════════════════════════════════════════════════════════
                    REASONING TRACE: abc123
═══════════════════════════════════════════════════════════════════
Query: "Compare Nvidia's stock price vs 52-week high"
───────────────────────────────────────────────────────────────────

[Iteration 1] ─────────────────────────────────────────────────────
THOUGHT: I need to get Nvidia's current stock price and 52-week
         high. I'll use the finance_data tool with ticker NVDA.

ACTION:  finance_data(ticker="NVDA", metrics=["price", "52w_high"])

OBSERVATION: {"price": 875.28, "52_week_high": 974.00}
─────────────────────────────────────────────────────── 245ms │ 156 tokens

[Iteration 2] ─────────────────────────────────────────────────────
THOUGHT: I have the data. Current price is $875.28, 52-week high
         is $974.00. The gap is $98.72 (10.1%). I should search
         for reasons behind this decline from the peak.

ACTION:  web_search(query="Nvidia stock decline from 52 week high reasons")

OBSERVATION: "Recent semiconductor export restrictions to China..."
─────────────────────────────────────────────────────── 1.2s │ 423 tokens

[Iteration 3] ─────────────────────────────────────────────────────
THOUGHT: I now have enough information to provide a complete answer.

FINAL ANSWER: [See below]
─────────────────────────────────────────────────────── 89ms │ 287 tokens

═══════════════════════════════════════════════════════════════════
SUMMARY
═══════════════════════════════════════════════════════════════════
Total Iterations: 3
Total Time: 1.53s
Total Tokens: 866
Tools Used: finance_data (1), web_search (1)
═══════════════════════════════════════════════════════════════════
```

---

## 1.8 How This Differs from Simple RAG

### RAG (Retrieval-Augmented Generation)

```
┌─────────┐     ┌───────────┐     ┌─────────┐     ┌──────────┐
│  Query  │────▶│  Retrieve │────▶│ Augment │────▶│ Generate │
└─────────┘     │ (Vector   │     │ (Add to │     │ (Single  │
                │  Search)  │     │ prompt) │     │  pass)   │
                └───────────┘     └─────────┘     └──────────┘

Characteristics:
- Single retrieval step
- Pre-defined retrieval mechanism
- No reasoning about what to retrieve
- No iteration based on results
- No multi-source synthesis
```

### ReAct Agent

```
┌─────────┐     ┌──────────────────────────────────────────────┐
│  Query  │────▶│                ReAct Loop                     │
└─────────┘     │  ┌─────────┐   ┌────────┐   ┌─────────────┐  │
                │  │ Reason  │──▶│  Act   │──▶│   Observe   │  │
                │  │ (Plan)  │   │ (Tool) │   │  (Integrate)│  │
                │  └────▲────┘   └────────┘   └──────┬──────┘  │
                │       └────────────────────────────┘         │
                │                    ↓                          │
                │              When satisfied                   │
                │                    ↓                          │
                │  ┌──────────────────────────────────────┐    │
                │  │            Final Answer               │    │
                │  └──────────────────────────────────────┘    │
                └──────────────────────────────────────────────┘

Characteristics:
- Multiple reasoning steps
- Dynamic tool selection
- Reasoning about what information is needed
- Iterative refinement
- Multi-source, multi-tool synthesis
```

### Comparison Matrix

| Aspect | Simple RAG | ReAct Agent |
|--------|-----------|-------------|
| **Retrieval** | Single, upfront | Multiple, on-demand |
| **Tool Selection** | Fixed (vector DB) | Dynamic (multiple tools) |
| **Reasoning** | Implicit | Explicit, traced |
| **Iteration** | None | Until satisfied |
| **Error Recovery** | None | Built-in |
| **Complex Queries** | Poor | Excellent |
| **Transparency** | Low | High (full trace) |
| **Latency** | Low (~1 LLM call) | Higher (N calls) |
| **Cost** | Low | Higher (N calls) |
| **Use Case** | Q&A over docs | Complex research |

### When to Use What

**Use RAG when:**
- Single knowledge source
- Questions answerable with one retrieval
- Latency critical
- Cost sensitive
- Domain-specific Q&A

**Use ReAct when:**
- Multiple tools/sources needed
- Complex, multi-part questions
- Real-time data required
- Calculations needed
- Explainability required
- Research-style queries

---

# PART 2: PRODUCTION ARCHITECTURE

## 2.1 Project Structure

```
reasoning_agent/
├── pyproject.toml                 # Project config, dependencies
├── .env.example                   # Environment template
├── .env                           # Actual secrets (gitignored)
│
├── src/
│   └── reasoning_agent/
│       ├── __init__.py
│       │
│       ├── core/                  # Core agent logic
│       │   ├── __init__.py
│       │   ├── agent.py           # Main ReActAgent class
│       │   ├── state.py           # AgentState, ReasoningTrace
│       │   ├── loop.py            # ReAct loop implementation
│       │   └── parser.py          # LLM output parsing
│       │
│       ├── tools/                 # Tool implementations
│       │   ├── __init__.py
│       │   ├── base.py            # BaseTool abstract class
│       │   ├── registry.py        # ToolRegistry
│       │   ├── web_search.py      # Web search tool
│       │   ├── finance.py         # Finance data tool
│       │   └── calculator.py      # Calculator tool
│       │
│       ├── llm/                   # LLM interface layer
│       │   ├── __init__.py
│       │   ├── client.py          # LLM client wrapper
│       │   ├── prompts.py         # Prompt templates
│       │   └── schemas.py         # Response schemas
│       │
│       ├── output/                # Output formatters
│       │   ├── __init__.py
│       │   ├── report.py          # Markdown report generator
│       │   └── trace.py           # Trace formatter
│       │
│       ├── config/                # Configuration
│       │   ├── __init__.py
│       │   └── settings.py        # Pydantic settings
│       │
│       └── utils/                 # Utilities
│           ├── __init__.py
│           ├── logging.py         # Structured logging setup
│           ├── retry.py           # Retry decorators
│           └── validation.py      # JSON repair utilities
│
├── tests/                         # Test suite
│   ├── __init__.py
│   ├── conftest.py                # Pytest fixtures
│   ├── unit/
│   │   ├── test_parser.py
│   │   ├── test_tools.py
│   │   └── test_state.py
│   └── integration/
│       └── test_agent.py
│
├── notebooks/
│   └── react_agent_tutorial.ipynb # Educational notebook
│
└── examples/
    └── run_agent.py               # Example usage script
```

## 2.2 Module Responsibilities

### Core Layer (`src/reasoning_agent/core/`)

| Module | Responsibility |
|--------|----------------|
| `agent.py` | Public API. Instantiates dependencies, exposes `run()` method |
| `state.py` | Immutable state dataclasses, state transitions |
| `loop.py` | ReAct loop orchestration, iteration management |
| `parser.py` | LLM output parsing, format detection, JSON extraction |

### Tools Layer (`src/reasoning_agent/tools/`)

| Module | Responsibility |
|--------|----------------|
| `base.py` | `BaseTool` ABC defining tool interface contract |
| `registry.py` | Tool registration, schema generation, dispatch |
| `web_search.py` | Web search implementation (Tavily/DuckDuckGo) |
| `finance.py` | Financial data fetching (yfinance) |
| `calculator.py` | Safe mathematical expression evaluation |

### LLM Layer (`src/reasoning_agent/llm/`)

| Module | Responsibility |
|--------|----------------|
| `client.py` | LLM API wrapper with retry, rate limiting |
| `prompts.py` | Jinja2 prompt templates |
| `schemas.py` | Pydantic models for LLM responses |

### Output Layer (`src/reasoning_agent/output/`)

| Module | Responsibility |
|--------|----------------|
| `report.py` | Markdown research report generation |
| `trace.py` | Reasoning trace formatting |

## 2.3 Agent Loop Design

```python
class ReActLoop:
    """
    Orchestrates the Thought → Action → Observation cycle.

    Design decisions:
    1. Single responsibility: Only manages iteration
    2. Dependency injection: Receives parser, tools, LLM client
    3. Observable: Emits events for each state transition
    4. Configurable: Max iterations, timeout from settings
    """

    async def run(self, query: str) -> AgentState:
        state = AgentState.initial(query)

        while not state.is_terminal:
            # 1. Generate thought
            state = await self._think(state)

            # 2. Check for final answer
            if state.final_answer:
                break

            # 3. Execute action
            state = await self._act(state)

            # 4. Check termination conditions
            state = self._check_termination(state)

        return state
```

### Loop State Machine

```
                          START
                            │
                            ▼
            ┌───────────────────────────────┐
            │         THINK                 │
            │  Generate thought via LLM     │
            └───────────────┬───────────────┘
                            │
                            ▼
            ┌───────────────────────────────┐
            │       PARSE OUTPUT            │
            │  Extract thought/action       │
            └───────────────┬───────────────┘
                            │
              ┌─────────────┴─────────────┐
              │                           │
        Has Action?                 Final Answer?
              │                           │
              ▼                           ▼
    ┌─────────────────┐         ┌─────────────────┐
    │      ACT        │         │    FINALIZE     │
    │  Execute tool   │         │  Return answer  │
    └────────┬────────┘         └─────────────────┘
             │
             ▼
    ┌─────────────────┐
    │    OBSERVE      │
    │ Append result   │
    └────────┬────────┘
             │
             ▼
    ┌─────────────────┐
    │ CHECK LIMITS    │
    │ Max iter/time?  │
    └────────┬────────┘
             │
    ┌────────┴────────┐
    │                 │
 Continue?         Force End
    │                 │
    ▼                 ▼
  THINK           FINALIZE
```

## 2.4 Tool Abstraction Layer

```python
from abc import ABC, abstractmethod
from pydantic import BaseModel

class ToolInput(BaseModel):
    """Base class for tool inputs. Subclass with specific fields."""
    pass

class ToolOutput(BaseModel):
    """Standardized tool output."""
    success: bool
    data: Any
    error: str | None = None
    metadata: dict = {}

class BaseTool(ABC):
    """
    Abstract base class for all tools.

    Contract:
    1. name: Unique identifier (used in tool calls)
    2. description: Human-readable (included in LLM prompt)
    3. input_schema: Pydantic model for validation
    4. execute(): Performs the actual operation
    5. to_json_schema(): Generates schema for LLM
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique tool identifier."""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """Description for LLM context."""
        ...

    @property
    @abstractmethod
    def input_schema(self) -> type[ToolInput]:
        """Pydantic model for input validation."""
        ...

    @abstractmethod
    async def execute(self, input_data: ToolInput) -> ToolOutput:
        """Execute tool with validated input."""
        ...

    def to_json_schema(self) -> dict:
        """Generate JSON Schema for LLM."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.input_schema.model_json_schema()
        }
```

## 2.5 Prompt Templates

```python
# Using Jinja2 for maintainable templates

SYSTEM_PROMPT = """
You are a research assistant that uses tools to find accurate information.
You MUST NOT guess or make up information. Always use tools to verify facts.

Available tools:
{% for tool in tools %}
## {{ tool.name }}
{{ tool.description }}
Parameters: {{ tool.parameters | tojson }}
{% endfor %}

Response format:
1. Always start with "Thought:" to explain your reasoning
2. If you need information, follow with "Action:" containing valid JSON
3. After receiving "Observation:", continue reasoning
4. When ready to answer, use "Final Answer:" with your complete response

Example:
Thought: I need to find the current price of AAPL stock.
Action: {"tool": "finance_data", "parameters": {"ticker": "AAPL"}}
Observation: {"price": 185.50, "currency": "USD"}
Thought: I now have the price. I can provide the answer.
Final Answer: Apple's current stock price is $185.50 USD.
"""

USER_PROMPT = """
Query: {{ query }}

{% if history %}
Previous reasoning:
{% for step in history %}
Thought: {{ step.thought }}
{% if step.action %}
Action: {{ step.action | tojson }}
Observation: {{ step.observation }}
{% endif %}
{% endfor %}
{% endif %}

Continue your reasoning:
"""
```

## 2.6 State Schema

```python
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

class TerminationReason(Enum):
    COMPLETED = "completed"           # Normal completion
    MAX_ITERATIONS = "max_iterations" # Hit iteration limit
    MAX_TIME = "max_time"             # Hit time limit
    ERROR = "error"                   # Unrecoverable error
    USER_ABORT = "user_abort"         # External termination

@dataclass(frozen=True)  # Immutable
class ToolCall:
    """Represents a parsed tool call from LLM output."""
    tool: str
    parameters: dict[str, Any]
    raw_json: str  # Original JSON for debugging

@dataclass(frozen=True)
class ReasoningStep:
    """Single iteration of the ReAct loop."""
    iteration: int
    thought: str
    action: ToolCall | None
    observation: str | None
    timestamp: datetime
    thought_tokens: int
    action_latency_ms: int | None

@dataclass
class AgentState:
    """
    Complete state of agent execution.

    Design: Append-only for steps, mutable for metadata.
    This enables efficient state updates while maintaining history.
    """

    # Identity
    trace_id: str
    query: str

    # Execution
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

    @classmethod
    def initial(cls, query: str) -> "AgentState":
        """Factory for initial state."""
        return cls(
            trace_id=str(uuid.uuid4()),
            query=query,
        )
```

## 2.7 Logging Strategy

```python
import structlog
from functools import wraps

# Configure structured logging
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.JSONRenderer()  # JSON output for log aggregation
    ],
    wrapper_class=structlog.stdlib.BoundLogger,
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
)

def log_step(func):
    """Decorator for logging ReAct loop steps."""
    @wraps(func)
    async def wrapper(self, state: AgentState, *args, **kwargs):
        logger = structlog.get_logger().bind(
            trace_id=state.trace_id,
            iteration=state.current_iteration,
        )

        logger.info(f"{func.__name__}.started")
        start = time.perf_counter()

        try:
            result = await func(self, state, *args, **kwargs)
            latency = (time.perf_counter() - start) * 1000
            logger.info(f"{func.__name__}.completed", latency_ms=latency)
            return result
        except Exception as e:
            logger.error(f"{func.__name__}.failed", error=str(e))
            raise

    return wrapper
```

## 2.8 Retry Strategy

```python
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

# Retry configuration for different failure modes

LLM_RETRY = retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type((RateLimitError, TimeoutError)),
)

TOOL_RETRY = retry(
    stop=stop_after_attempt(2),
    wait=wait_exponential(multiplier=0.5, min=1, max=5),
    retry=retry_if_exception_type((ConnectionError, TimeoutError)),
)

# Usage
class LLMClient:
    @LLM_RETRY
    async def complete(self, prompt: str) -> str:
        ...

class WebSearchTool(BaseTool):
    @TOOL_RETRY
    async def execute(self, input_data: ToolInput) -> ToolOutput:
        ...
```

## 2.9 Stop Conditions

```python
@dataclass
class StopConditions:
    """Configuration for loop termination."""

    max_iterations: int = 10          # Hard limit on reasoning steps
    max_time_seconds: float = 120.0   # Total execution timeout
    max_tokens: int = 50000           # Token budget
    max_consecutive_errors: int = 3   # Errors before giving up

class TerminationChecker:
    """Evaluates stop conditions after each iteration."""

    def __init__(self, conditions: StopConditions):
        self.conditions = conditions
        self.consecutive_errors = 0

    def check(self, state: AgentState) -> TerminationReason | None:
        # Check iteration limit
        if state.current_iteration >= self.conditions.max_iterations:
            return TerminationReason.MAX_ITERATIONS

        # Check time limit
        elapsed = (datetime.now() - state.start_time).total_seconds()
        if elapsed >= self.conditions.max_time_seconds:
            return TerminationReason.MAX_TIME

        # Check token budget
        if state.total_tokens >= self.conditions.max_tokens:
            return TerminationReason.MAX_ITERATIONS  # Treat as iteration limit

        # Check error threshold
        if self.consecutive_errors >= self.conditions.max_consecutive_errors:
            return TerminationReason.ERROR

        return None  # Continue
```

## 2.10 Configuration Management

```python
from pydantic_settings import BaseSettings
from functools import lru_cache

class Settings(BaseSettings):
    """
    Application configuration with environment variable support.

    Precedence: .env file < environment variables < explicit values
    """

    # LLM Configuration
    llm_provider: str = "anthropic"
    llm_model: str = "claude-sonnet-4-20250514"
    llm_api_key: str  # Required
    llm_temperature: float = 0.0
    llm_max_tokens: int = 4096

    # Tool Configuration
    tavily_api_key: str | None = None
    use_duckduckgo_fallback: bool = True

    # Agent Configuration
    max_iterations: int = 10
    max_time_seconds: float = 120.0
    max_tokens: int = 50000

    # Logging
    log_level: str = "INFO"
    log_format: str = "json"  # "json" or "console"

    # Debug
    debug_mode: bool = False
    save_traces: bool = True
    trace_output_dir: str = "./traces"

    class Config:
        env_file = ".env"
        env_prefix = "REACT_AGENT_"  # All env vars prefixed

@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton."""
    return Settings()
```

---

## Summary: Architecture Principles

1. **Separation of Concerns**: Each module has one job
2. **Dependency Injection**: Components receive dependencies, enabling testing
3. **Immutable State**: State transitions create new states (auditability)
4. **Structured Logging**: Every action is logged with context
5. **Explicit Error Handling**: Errors are typed and recoverable where possible
6. **Configuration as Code**: Environment-driven configuration
7. **Tool Abstraction**: Tools implement a common interface
8. **Observable Execution**: Full reasoning traces for debugging

This architecture supports:
- Unit testing each component in isolation
- Swapping LLM providers without code changes
- Adding new tools by implementing BaseTool
- Scaling via async/await patterns
- Debugging via complete reasoning traces
- Production monitoring via structured logs
