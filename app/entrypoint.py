"""
app/entrypoint.py — Starts all 9 A2A agent servers + 2 MCP servers.

Each agent server is an asyncio task wrapped by supervisor.py.
MCP servers run as separate asyncio tasks (no supervision needed — they're stateless).

Called once during FastAPI app startup via lifespan context.
Fails loud (raises exception) if any agent fails to bind on startup.
"""

from __future__ import annotations

import asyncio
import socket

from app.agents.a2a_servers.ceo_server import run_ceo_server
from app.agents.a2a_servers.cto_server import run_cto_server
from app.agents.a2a_servers.devops_server import run_devops_server
from app.agents.a2a_servers.engineer_server import run_engineer_server
from app.agents.a2a_servers.marketing_server import run_marketing_server
from app.agents.a2a_servers.product_manager_server import run_pm_server
from app.agents.a2a_servers.qa_server import run_qa_server
from app.agents.a2a_servers.research_server import run_research_server
from app.agents.a2a_servers.reviewer_server import run_reviewer_server
from app.core.config import settings
from app.core.logging import get_logger
from app.core.supervisor import supervise

logger = get_logger(__name__)

# Agent registry: (name, factory_fn, port)
_AGENTS = [
    ("ceo", run_ceo_server, settings.ceo_port),
    ("cto", run_cto_server, settings.cto_port),
    ("product_manager", run_pm_server, settings.pm_port),
    ("engineer", run_engineer_server, settings.engineer_port),
    ("reviewer", run_reviewer_server, settings.reviewer_port),
    ("devops", run_devops_server, settings.devops_port),
    ("qa", run_qa_server, settings.qa_port),
    ("marketing", run_marketing_server, settings.marketing_port),
    ("research", run_research_server, settings.research_port),
]

# Background tasks kept alive so they're not garbage-collected
_tasks: list[asyncio.Task] = []


def _port_is_free(host: str, port: int) -> bool:
    """Check if a port is available before trying to bind."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1)
        result = s.connect_ex((host, port))
        return result != 0  # non-zero means port is free


async def start_all_agents() -> None:
    """Start all 9 A2A agent servers as supervised asyncio tasks.

    Checks port availability first — fails loud if any port is already in use.
    Each agent is wrapped in supervise() which handles restart + down-marking.
    """
    # Pre-flight port check
    for name, _, port in _AGENTS:
        if not _port_is_free(settings.agent_host, port):
            msg = f"STARTUP FAILURE: Port {port} for agent '{name}' is already in use on {settings.agent_host}"
            logger.error("port_conflict", agent=name, port=port)
            raise RuntimeError(msg)

    # Launch all agents as supervised background tasks
    for name, factory, port in _AGENTS:
        task = asyncio.create_task(
            supervise(name=name, factory=factory),
            name=f"agent_{name}",
        )
        _tasks.append(task)
        logger.info("agent_task_started", agent=name, port=port)

    # Small startup delay to let servers bind
    await asyncio.sleep(2)

    # Verify all agents bound successfully
    binding_failures = []
    for name, _, port in _AGENTS:
        if _port_is_free(settings.agent_host, port):
            # Port is still free = agent failed to bind
            binding_failures.append(f"{name}:{port}")

    if binding_failures:
        msg = f"STARTUP FAILURE: Agents failed to bind: {', '.join(binding_failures)}"
        logger.error("binding_failures", agents=binding_failures)
        raise RuntimeError(msg)

    logger.info("all_agents_started", count=len(_AGENTS))


async def stop_all_agents() -> None:
    """Cancel all agent tasks on shutdown."""
    for task in _tasks:
        if not task.done():
            task.cancel()
    if _tasks:
        await asyncio.gather(*_tasks, return_exceptions=True)
    _tasks.clear()
    logger.info("all_agents_stopped")
