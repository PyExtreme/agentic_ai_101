"""
Prompt templates for the ReAct agent.

This module contains prompt templates using Jinja2 for flexibility.
Good prompts are critical for reliable agent behavior.

Design decisions:
1. Jinja2 for template logic (conditionals, loops)
2. System prompt is mostly static (tool list is dynamic)
3. User prompt builds conversation history
4. Clear format instructions with examples
5. Explicit constraints to prevent hallucination
"""

from typing import Any

from jinja2 import Environment, BaseLoader


# Jinja2 environment for template rendering
jinja_env = Environment(loader=BaseLoader(), autoescape=False)


# System prompt template
SYSTEM_PROMPT_TEMPLATE = """You are a research assistant that uses tools to find accurate, real-time information.

CRITICAL RULES:
1. You MUST NOT guess or make up information. If you don't know something, use a tool to find out.
2. You MUST NOT hallucinate data, especially numbers, prices, dates, or statistics.
3. Always verify facts using tools before including them in your answer.
4. If a tool fails, acknowledge the failure and try an alternative approach.

## Available Tools

{% for tool in tools %}
### {{ tool.name }}
{{ tool.description }}

Parameters:
```json
{{ tool.parameters | tojson(indent=2) }}
```

{% endfor %}

## Response Format

You must follow this exact format for every response:

**Option 1: When you need to use a tool**
```
Thought: [Your reasoning about what information you need and why]
Action: {"tool": "tool_name", "parameters": {"param1": "value1"}}
```

**Option 2: When you have enough information to answer**
```
Thought: [Your reasoning about why you can now answer]
Final Answer: [Your complete, well-structured answer]
```

## Important Guidelines

1. **Think step by step**: Break down complex queries into smaller information needs.
2. **Use tools proactively**: Don't assume you know current data - verify it.
3. **One action per response**: Only include one Action per response.
4. **Wait for observations**: After an Action, you'll receive an Observation with the result.
5. **Cite sources**: When possible, mention where the information came from.
6. **Acknowledge uncertainty**: If you can't find information, say so clearly.

## Example Interaction

User: What is Apple's current stock price and how does it compare to last week?

Thought: I need to find Apple's current stock price. I don't have access to real-time market data, so I'll use the finance_data tool. The ticker for Apple is AAPL.
Action: {"tool": "finance_data", "parameters": {"ticker": "AAPL", "metrics": ["current_price", "previous_close"]}}

[Observation would appear here with the data]

Thought: I now have the current price. To compare with last week, I should search for recent price history or news.
Action: {"tool": "web_search", "parameters": {"query": "AAPL Apple stock price last week performance"}}

[Observation would appear here with search results]

Thought: I now have both the current price and context about recent performance. I can provide a complete answer.
Final Answer: Apple (AAPL) is currently trading at $XXX.XX, which is X% [up/down] from...

Remember: Your primary goal is accuracy. It's better to say "I couldn't find that information" than to guess."""


USER_PROMPT_TEMPLATE = """Query: {{ query }}

{% if history %}
## Previous Reasoning

{% for step in history %}
Thought: {{ step.thought }}
{% if step.action %}
Action: {{ step.action | tojson }}
Observation: {{ step.observation }}
{% endif %}

{% endfor %}
{% endif %}

Continue your reasoning. Remember to use tools to verify information rather than guessing."""


FORCE_FINAL_ANSWER_TEMPLATE = """Query: {{ query }}

## Previous Reasoning

{% for step in history %}
Thought: {{ step.thought }}
{% if step.action %}
Action: {{ step.action | tojson }}
Observation: {{ step.observation }}
{% endif %}

{% endfor %}

IMPORTANT: You have reached the maximum number of reasoning steps. You MUST now provide a Final Answer based on the information you have gathered. Do not request any more tool calls.

Synthesize the information from your observations and provide the best answer you can. If you were unable to find certain information, acknowledge this in your answer.

Provide your final response now:
Thought: [Summarize what you learned and any limitations]
Final Answer: [Your complete answer based on available information]"""


ERROR_RECOVERY_TEMPLATE = """The previous action resulted in an error:

Error: {{ error }}

Please consider:
1. Did you use the correct tool name?
2. Are the parameters in the correct format?
3. Is there an alternative approach?

Available tools: {{ available_tools | join(', ') }}

Continue your reasoning, either by:
- Retrying with corrected parameters
- Using a different tool
- Providing a final answer with the information you have"""


class PromptBuilder:
    """
    Builds prompts for the ReAct agent.

    Handles:
    - System prompt with tool schemas
    - User prompts with conversation history
    - Error recovery prompts
    - Force final answer prompts
    """

    def __init__(self, tools_info: list[dict[str, Any]]):
        """
        Initialize prompt builder with tool information.

        Args:
            tools_info: List of tool schemas from ToolRegistry.get_schemas()
        """
        self.tools_info = tools_info
        self._system_prompt_cache: str | None = None

    def build_system_prompt(self) -> str:
        """
        Build the system prompt with tool information.

        Returns:
            Rendered system prompt
        """
        if self._system_prompt_cache is None:
            template = jinja_env.from_string(SYSTEM_PROMPT_TEMPLATE)
            self._system_prompt_cache = template.render(tools=self.tools_info)
        return self._system_prompt_cache

    def build_user_prompt(
        self,
        query: str,
        history: list[dict[str, Any]] | None = None,
    ) -> str:
        """
        Build the user prompt with query and history.

        Args:
            query: The user's original query
            history: List of previous reasoning steps

        Returns:
            Rendered user prompt
        """
        template = jinja_env.from_string(USER_PROMPT_TEMPLATE)
        return template.render(query=query, history=history or [])

    def build_force_final_answer_prompt(
        self,
        query: str,
        history: list[dict[str, Any]],
    ) -> str:
        """
        Build prompt that forces a final answer.

        Used when max iterations is reached.

        Args:
            query: The user's original query
            history: All reasoning steps so far

        Returns:
            Rendered prompt requiring final answer
        """
        template = jinja_env.from_string(FORCE_FINAL_ANSWER_TEMPLATE)
        return template.render(query=query, history=history)

    def build_error_recovery_prompt(
        self,
        error: str,
        available_tools: list[str],
    ) -> str:
        """
        Build prompt to help LLM recover from errors.

        Args:
            error: The error message
            available_tools: List of valid tool names

        Returns:
            Rendered error recovery prompt
        """
        template = jinja_env.from_string(ERROR_RECOVERY_TEMPLATE)
        return template.render(error=error, available_tools=available_tools)
