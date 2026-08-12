"""
app/agents/a2a_client.py — Wrapper around the a2a-sdk client.

Responsibilities:
1. Send A2A messages to any agent server (by port / URL)
2. Record every send as a "direct_a2a" TraceEvent in TraceStore [v5]
3. Timeout handling
4. Typed exceptions
5. Retry via core/retry.py

All direct agent-to-agent calls (Rule 7) pass through here.
Graph-driven calls in orchestrator_graph.py also use this client,
but record their hops as "graph" hops separately.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

import httpx

from app.agents.tracing import trace_store
from app.core.config import settings
from app.core.logging import get_logger
from app.core.retry import with_retry_http
from app.models.agent_schemas import TraceEvent

logger = get_logger(__name__)

# A2A request timeout — generous for LLM calls, short enough to detect hung agents
_A2A_TIMEOUT = 120.0  # seconds


class A2AError(Exception):
    """Base exception for A2A communication failures."""

    def __init__(self, agent: str, message: str, status_code: int | None = None) -> None:
        self.agent = agent
        self.status_code = status_code
        super().__init__(f"A2A error → {agent}: {message}")


class A2ATimeoutError(A2AError):
    """Raised when an A2A request times out."""


class A2ADownError(A2AError):
    """Raised when the target agent is marked 'down' by the supervisor."""


def _agent_url(host: str, port: int) -> str:
    return f"http://{host}:{port}"


@with_retry_http
async def _send_a2a_request(
    url: str,
    payload: dict[str, Any],
    timeout: float = _A2A_TIMEOUT,
) -> dict[str, Any]:
    """Low-level HTTP POST to an A2A server. Returns the JSON response."""
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(f"{url}/", json=payload)
        resp.raise_for_status()
        return resp.json()  # type: ignore[return-value]


async def send_to_agent(
    *,
    source_agent: str,
    source_framework: str,
    target_agent: str,
    target_port: int,
    payload: dict[str, Any],
    run_id: str,
    hop_type: str = "direct_a2a",
    round_num: int | None = None,
    payload_summary: str = "",
) -> dict[str, Any]:
    """Send a message to another agent's A2A server and record the hop in TraceStore.

    Args:
        source_agent: Name of the sending agent (for trace).
        source_framework: Framework running in the source agent (for trace).
        target_agent: Name of the receiving agent (for trace + logging).
        target_port: Port the target A2A server is listening on.
        payload: The JSON body to send (typically {"message": ..., "run_id": ...}).
        run_id: Current pipeline run ID.
        hop_type: "direct_a2a" (default) or "graph" (set by orchestrator).
        round_num: Negotiation round number if in an Engineer↔Reviewer or Engineer↔QA loop.
        payload_summary: Short human-readable summary for the trace.

    Returns:
        Parsed JSON response from the target agent.

    Raises:
        A2ADownError: If the target agent is marked down by the supervisor.
        A2ATimeoutError: If the request times out.
        A2AError: For other A2A communication failures.
    """
    from app.core.supervisor import is_agent_up  # avoid circular import at module level

    # Check agent is up before sending (Rule 18)
    if not is_agent_up(target_agent):
        event = TraceEvent(
            run_id=run_id,
            source_agent=source_agent,
            target_agent=target_agent,
            framework=source_framework,
            timestamp=datetime.now(timezone.utc),
            hop_type=hop_type,  # type: ignore[arg-type]
            round_num=round_num,
            success=False,
            payload_summary=payload_summary or f"BLOCKED: {target_agent} is down",
            error=f"Agent {target_agent} is marked 'down' by supervisor",
        )
        await trace_store.record(event)
        raise A2ADownError(
            agent=target_agent,
            message=f"Agent '{target_agent}' is currently down (supervisor marked it down after restart cap).",
        )

    url = _agent_url(settings.agent_host, target_port)
    success = False
    error_str: str | None = None
    response: dict[str, Any] = {}

    try:
        response = await _send_a2a_request(url, payload)
        success = True
        return response
    except httpx.TimeoutException as e:
        error_str = f"Timeout: {e}"
        raise A2ATimeoutError(agent=target_agent, message=str(e)) from e
    except httpx.HTTPStatusError as e:
        error_str = f"HTTP {e.response.status_code}: {e.response.text[:200]}"
        raise A2AError(
            agent=target_agent,
            message=error_str,
            status_code=e.response.status_code,
        ) from e
    except Exception as e:
        error_str = str(e)
        raise A2AError(agent=target_agent, message=str(e)) from e
    finally:
        # Always record the hop — success or failure
        event = TraceEvent(
            run_id=run_id,
            source_agent=source_agent,
            target_agent=target_agent,
            framework=source_framework,
            timestamp=datetime.now(timezone.utc),
            hop_type=hop_type,  # type: ignore[arg-type]
            round_num=round_num,
            success=success,
            payload_summary=payload_summary,
            error=error_str,
        )
        await trace_store.record(event)
        logger.info(
            "a2a_send",
            source=source_agent,
            target=target_agent,
            hop_type=hop_type,
            success=success,
            run_id=run_id,
        )
