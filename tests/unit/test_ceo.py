"""
tests/unit/test_ceo.py — Unit tests for CEO agent core logic.
LLM is mocked — no real API calls.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.mark.asyncio
async def test_ceo_server_health(mock_env_vars):
    """CEO A2A server starts and responds to requests."""
    from fastapi.testclient import TestClient

    with patch("app.agents.a2a_servers.ceo_server.Runner") as mock_runner:
        mock_result = MagicMock()
        mock_result.final_output = "CEO acknowledges request"
        mock_runner.run = AsyncMock(return_value=mock_result)
        with (
            patch(
                "app.agents.a2a_servers.ceo_server.reflect_on_output",
                new=AsyncMock(return_value="CEO acknowledges request"),
            ),
            patch("app.agents.a2a_servers.ceo_server.get_vector_store") as mock_vs,
        ):
            mock_store = MagicMock()
            mock_store.query = AsyncMock(return_value=[])
            mock_store.add = AsyncMock()
            mock_vs.return_value = mock_store
            from app.agents.a2a_servers.ceo_server import _app

            client = TestClient(_app)
            resp = client.post("/", json={"message": "Build a todo app", "run_id": "test-run-1"})
            assert resp.status_code == 200
            data = resp.json()
            assert data["agent"] == "ceo"
            assert "response" in data


@pytest.mark.asyncio
async def test_ceo_agent_card(mock_env_vars):
    """CEO agent card endpoint is reachable."""
    from fastapi.testclient import TestClient

    from app.agents.a2a_servers.ceo_server import _app

    client = TestClient(_app)
    resp = client.get("/.well-known/agent.json")
    assert resp.status_code == 200
    data = resp.json()
    assert "name" in data or "CEO" in str(data)
