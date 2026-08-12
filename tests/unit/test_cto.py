"""
tests/unit/test_cto.py — Unit tests for CTO agent.
LLM is mocked.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.mark.asyncio
async def test_cto_returns_tech_plan(mock_env_vars):
    with (
        patch("app.agents.a2a_servers.cto_server.Runner") as mock_runner,
        patch("app.agents.a2a_servers.cto_server.get_vector_store") as mock_vs,
    ):
        mock_result = MagicMock()
        mock_result.final_output = '{"summary":"Use FastAPI","tech_stack":["FastAPI","PostgreSQL"],"architecture_decisions":[],"implementation_steps":["Step 1"],"risks":[]}'
        mock_runner.run = AsyncMock(return_value=mock_result)
        mock_store = MagicMock()
        mock_store.query = AsyncMock(return_value=[])
        mock_store.add = AsyncMock()
        mock_vs.return_value = mock_store
        from fastapi.testclient import TestClient

        from app.agents.a2a_servers.cto_server import _app

        client = TestClient(_app)
        resp = client.post("/", json={"message": "Build a REST API", "run_id": "test-run-cto"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["agent"] == "cto"
        assert "tech_plan" in data
        assert data["tech_plan"]["summary"] == "Use FastAPI"
