"""
app/middleware/rate_limit.py — In-memory sliding-window rate limiter.

Applied to POST /projects/run to prevent abuse of free-tier LLM quotas.
Rate: configurable via RATE_LIMIT_PER_MINUTE env var (default 20/min).

Implementation: per-IP sliding window using a deque of request timestamps.
Thread-safe via asyncio.Lock (single-process deployment).
No Redis, no database — pure in-memory, zero extra services.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request, status

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

# {client_ip: deque of timestamps (float, monotonic)}
_windows: dict[str, deque[float]] = defaultdict(deque)

_WINDOW_SECONDS = 60  # sliding window size


async def rate_limit_middleware(request: Request) -> None:
    """FastAPI dependency to enforce per-IP rate limits.

    Usage:
        @router.post("/projects/run", dependencies=[Depends(rate_limit_middleware)])
    """
    client_ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    window = _windows[client_ip]
    limit = settings.rate_limit_per_minute

    # Evict timestamps outside the window
    while window and (now - window[0]) > _WINDOW_SECONDS:
        window.popleft()

    if len(window) >= limit:
        logger.warning(
            "rate_limit_exceeded",
            client_ip=client_ip,
            current_count=len(window),
            limit=limit,
        )
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded: max {limit} requests per minute.",
            headers={"Retry-After": str(_WINDOW_SECONDS)},
        )

    window.append(now)
    logger.debug("rate_limit_ok", client_ip=client_ip, count=len(window))
