"""
app/core/retry.py — Shared tenacity retry decorator.

Applied to: every LLM call, A2A send, MCP tool call.
Policy: exponential backoff on 429 / rate limits / 5xx / network errors.
"""
from __future__ import annotations

import functools
from typing import Any, Callable, TypeVar

from tenacity import (
    AsyncRetrying,
    RetryError,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from app.core.logging import get_logger

logger = get_logger(__name__)

F = TypeVar("F", bound=Callable[..., Any])


def is_retryable_exception(exc: BaseException) -> bool:
    """Return True if exception is a rate-limit (429), server error (5xx), or network failure."""
    if isinstance(exc, (ConnectionError, TimeoutError, OSError)):
        return True

    # Check status_code attribute on exception or exception.response
    status_code = getattr(exc, "status_code", None) or getattr(
        getattr(exc, "response", None), "status_code", None
    )
    if status_code in (429, 500, 502, 503, 504):
        return True

    err_str = str(exc).lower()
    if "rate limit" in err_str or "429" in err_str or "too many requests" in err_str or "tpd" in err_str:
        return True

    return False


def with_retry(func: F) -> F:
    """Decorator: wraps an async function with exponential backoff retry on 429/network errors (max 5 attempts)."""

    @functools.wraps(func)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(5),
                wait=wait_exponential_jitter(initial=3, max=25, jitter=2),
                retry=retry_if_exception(is_retryable_exception),
                reraise=True,
            ):
                with attempt:
                    return await func(*args, **kwargs)
        except RetryError as e:
            logger.error(
                "retry_exhausted",
                function=func.__qualname__,
                error=str(e),
            )
            raise

    return wrapper  # type: ignore[return-value]


def with_retry_http(func: F) -> F:
    """Decorator: same as with_retry for HTTP calls."""
    return with_retry(func)
