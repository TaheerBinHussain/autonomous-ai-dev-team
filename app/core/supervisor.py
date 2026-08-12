"""
app/core/supervisor.py — Runtime supervision for the 9 A2A agent asyncio tasks.

Each agent task is wrapped in a supervisor coroutine that:
1. Catches unhandled exceptions during a run
2. Restarts the agent with exponential backoff
3. Caps restarts at `supervisor_max_restarts` within a rolling `supervisor_window_seconds`
4. After the cap, marks the agent as "down" in shared `agent_status` dict
5. Exposes `agent_status` for /health/agents and the orchestrator (Rule 18)

Philosophy: Same "cap it, don't loop forever" rule as negotiation loops (Rules 8, 10).
"""
from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Awaitable, Callable
from typing import Any

from app.core.config import settings
from app.core.logging import get_logger
from app.models.agent_schemas import AgentStatus

logger = get_logger(__name__)

# Shared state — imported by orchestrator_graph.py and routes_agents.py
agent_status: dict[str, AgentStatus] = {}


def _init_agent_status(name: str) -> None:
    """Initialise or reset agent status to 'up'."""
    agent_status[name] = AgentStatus(
        name=name,
        status="up",
        restart_count=0,
        last_error=None,
    )


async def supervise(
    name: str,
    factory: Callable[[], Awaitable[Any]],
) -> None:
    """Supervisor coroutine for a single agent.

    Args:
        name: Human-readable agent name (e.g., "ceo", "engineer").
        factory: Async callable that starts the agent server. Should run
                 indefinitely (it's an A2A server serving requests).
                 Called again on restart.
    """
    _init_agent_status(name)
    restart_times: deque[float] = deque()

    while True:
        try:
            logger.info("agent_starting", agent=name)
            await factory()
            # factory() returned normally — unexpected, treat as success and exit
            logger.info("agent_exited_normally", agent=name)
            break

        except asyncio.CancelledError:
            logger.info("agent_cancelled", agent=name)
            raise  # Propagate cancellation — don't restart on intentional shutdown

        except Exception as exc:  # noqa: BLE001
            now = time.monotonic()
            window = settings.supervisor_window_seconds

            # Prune timestamps outside the rolling window
            while restart_times and (now - restart_times[0]) > window:
                restart_times.popleft()

            restart_count = len(restart_times)
            current_status = agent_status.get(name)

            logger.error(
                "agent_crashed",
                agent=name,
                error=str(exc),
                restart_count=restart_count,
                max_restarts=settings.supervisor_max_restarts,
            )

            if restart_count >= settings.supervisor_max_restarts:
                # Cap reached — mark down, stop restarting
                agent_status[name] = AgentStatus(
                    name=name,
                    status="down",
                    restart_count=restart_count,
                    last_error=str(exc),
                )
                logger.error(
                    "agent_marked_down",
                    agent=name,
                    restart_count=restart_count,
                )
                break  # Exit supervisor loop — agent stays down until process restart

            # Record this restart timestamp
            restart_times.append(now)
            new_count = len(restart_times)
            agent_status[name] = AgentStatus(
                name=name,
                status="up",
                restart_count=new_count,
                last_error=str(exc),
            )

            # Exponential backoff before restart: 2^n seconds (max 60)
            backoff = min(2 ** (new_count - 1), 60)
            logger.info("agent_restarting", agent=name, backoff_seconds=backoff)
            await asyncio.sleep(backoff)


def get_all_statuses() -> dict[str, AgentStatus]:
    """Return a snapshot of all agent statuses. Called by /health/agents."""
    return dict(agent_status)


def is_agent_up(name: str) -> bool:
    """Check if a specific agent is currently up. Called by orchestrator before routing.

    If the agent is not in agent_status (e.g. running via uvicorn without the supervisor),
    we assume it is up. Only return False if explicitly marked 'down'.
    """
    status = agent_status.get(name)
    if status is None:
        return True  # No supervisor tracking → assume up
    return status.status != "down"
