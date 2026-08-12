"""
tests/unit/test_supervisor.py — [v5] Unit tests for agent supervisor.

Tests:
- Normal agent operation (no crash)
- Agent crash → restart with backoff
- Restart cap reached → agent marked 'down'
- CancelledError propagates (intentional shutdown, no restart)
"""
from __future__ import annotations

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.models.agent_schemas import AgentStatus


@pytest.mark.asyncio
async def test_agent_runs_normally():
    """Supervisor completes cleanly when factory exits normally."""
    from app.core.supervisor import supervise, agent_status

    call_count = 0

    async def ok_factory():
        nonlocal call_count
        call_count += 1
        # Returns immediately (normal exit)

    await supervise(name="test_normal", factory=ok_factory)
    assert call_count == 1
    assert agent_status.get("test_normal") is not None
    assert agent_status["test_normal"].status == "up"


@pytest.mark.asyncio
async def test_agent_restarts_after_crash():
    """Supervisor restarts agent on exception, up to the cap."""
    from app.core.supervisor import supervise, agent_status, _init_agent_status

    crash_count = 0
    max_crashes = 2  # Let it crash twice then succeed

    async def flaky_factory():
        nonlocal crash_count
        if crash_count < max_crashes:
            crash_count += 1
            raise RuntimeError(f"Crash #{crash_count}")
        # Third call succeeds

    # Patch sleep to avoid real waiting
    with patch("app.core.supervisor.asyncio.sleep", new=AsyncMock()):
        with patch("app.core.supervisor.settings") as mock_settings:
            mock_settings.supervisor_max_restarts = 3
            mock_settings.supervisor_window_seconds = 300
            await supervise(name="test_restart", factory=flaky_factory)

    assert crash_count == max_crashes
    # Agent should be marked up (it eventually succeeded)
    assert agent_status.get("test_restart") is not None


@pytest.mark.asyncio
async def test_agent_marked_down_after_cap():
    """After max_restarts crashes in window, agent is marked 'down' and supervisor stops."""
    from app.core.supervisor import supervise, agent_status

    crash_count = 0

    async def always_crashes():
        nonlocal crash_count
        crash_count += 1
        raise RuntimeError(f"Always crash #{crash_count}")

    with patch("app.core.supervisor.asyncio.sleep", new=AsyncMock()):
        with patch("app.core.supervisor.settings") as mock_settings:
            mock_settings.supervisor_max_restarts = 3
            mock_settings.supervisor_window_seconds = 300
            await supervise(name="test_down", factory=always_crashes)

    # Should have been called exactly max_restarts + 1 times (initial + 3 restarts)
    assert crash_count == 4  # 1 initial + 3 restarts

    # Agent should be marked down
    status = agent_status.get("test_down")
    assert status is not None
    assert status.status == "down"
    assert status.restart_count >= 3
    assert status.last_error is not None


@pytest.mark.asyncio
async def test_cancelled_error_propagates():
    """CancelledError is NOT caught by supervisor — it propagates for clean shutdown."""
    from app.core.supervisor import supervise

    async def cancelled_factory():
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await supervise(name="test_cancel", factory=cancelled_factory)


@pytest.mark.asyncio
async def test_is_agent_up_function():
    """is_agent_up() returns correct status from agent_status dict."""
    from app.core.supervisor import agent_status, is_agent_up

    agent_status["test_up_agent"] = AgentStatus(name="test_up_agent", status="up")
    agent_status["test_down_agent"] = AgentStatus(name="test_down_agent", status="down")

    assert is_agent_up("test_up_agent") is True
    assert is_agent_up("test_down_agent") is False
    assert is_agent_up("nonexistent_agent") is True  # Unknown agents default to up (not supervised)


@pytest.mark.asyncio
async def test_get_all_statuses():
    """get_all_statuses() returns a snapshot of the current statuses."""
    from app.core.supervisor import agent_status, get_all_statuses

    agent_status["snap_agent"] = AgentStatus(name="snap_agent", status="up", restart_count=1)
    statuses = get_all_statuses()
    assert "snap_agent" in statuses
    assert statuses["snap_agent"].status == "up"
