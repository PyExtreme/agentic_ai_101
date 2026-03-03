"""
Retry utilities for resilient external calls.

This module provides configurable retry decorators using tenacity.
Different retry strategies are used for different failure modes:

1. LLM API calls: Longer backoff, more retries (expensive to fail)
2. Tool calls: Shorter backoff, fewer retries (can recover differently)
3. Rate limits: Exponential backoff with jitter
"""

import asyncio
import random
from collections.abc import Callable
from functools import wraps
from typing import Any, ParamSpec, TypeVar

from tenacity import (
    AsyncRetrying,
    RetryCallState,
    RetryError,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from reasoning_agent.utils.logging import get_logger

logger = get_logger(__name__)

P = ParamSpec("P")
T = TypeVar("T")


class RetryableError(Exception):
    """Base class for errors that should trigger retry."""

    pass


class RateLimitError(RetryableError):
    """API rate limit exceeded."""

    pass


class TransientError(RetryableError):
    """Temporary error that may succeed on retry."""

    pass


def log_retry(retry_state: RetryCallState) -> None:
    """Log retry attempts for observability."""
    logger.warning(
        "retry_attempt",
        attempt=retry_state.attempt_number,
        error=str(retry_state.outcome.exception()) if retry_state.outcome else None,
    )


def with_retry(
    max_attempts: int = 3,
    min_wait: float = 1.0,
    max_wait: float = 10.0,
    retry_on: tuple[type[Exception], ...] = (RetryableError,),
) -> Callable[[Callable[P, T]], Callable[P, T]]:
    """
    Decorator factory for retry behavior.

    Creates a decorator that will retry the wrapped function on specified
    exceptions with exponential backoff.

    Args:
        max_attempts: Maximum number of attempts before giving up
        min_wait: Minimum wait time between retries (seconds)
        max_wait: Maximum wait time between retries (seconds)
        retry_on: Tuple of exception types to retry on

    Returns:
        Decorator function

    Usage:
        @with_retry(max_attempts=3, retry_on=(RateLimitError,))
        async def call_api():
            ...
    """

    def decorator(func: Callable[P, T]) -> Callable[P, T]:
        @wraps(func)
        async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(max_attempts),
                wait=wait_exponential(multiplier=1, min=min_wait, max=max_wait),
                retry=retry_if_exception_type(retry_on),
                before_sleep=log_retry,
            ):
                with attempt:
                    return await func(*args, **kwargs)  # type: ignore
            raise RuntimeError("Retry exhausted")  # Should not reach here

        @wraps(func)
        def sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            # For sync functions, use simple retry loop
            last_error: Exception | None = None
            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                except retry_on as e:
                    last_error = e
                    if attempt < max_attempts - 1:
                        wait_time = min(min_wait * (2**attempt), max_wait)
                        # Add jitter
                        wait_time *= 0.5 + random.random()
                        logger.warning(
                            "retry_attempt",
                            attempt=attempt + 1,
                            error=str(e),
                            wait_seconds=wait_time,
                        )
                        import time

                        time.sleep(wait_time)

            raise last_error or RuntimeError("Retry exhausted")

        # Return appropriate wrapper based on function type
        if asyncio.iscoroutinefunction(func):
            return async_wrapper  # type: ignore
        return sync_wrapper

    return decorator


# Pre-configured retry decorators for common use cases

LLM_RETRY = with_retry(
    max_attempts=3,
    min_wait=2.0,
    max_wait=30.0,
    retry_on=(RateLimitError, TransientError, ConnectionError, TimeoutError),
)

TOOL_RETRY = with_retry(
    max_attempts=2,
    min_wait=1.0,
    max_wait=5.0,
    retry_on=(TransientError, ConnectionError, TimeoutError),
)
