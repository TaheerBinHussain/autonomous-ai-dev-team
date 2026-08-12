"""
tests/unit/test_product_manager.py — Unit tests for Product Manager agent.
LLM is mocked.
"""
from __future__ import annotations
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.mark.asyncio
async def test_pm_returns_requirements(mock_env_vars):
    pm_json = '{"overview":"Todo API","user_stories":[{"title":"Create todo","description":"User can create","acceptance_criteria":["POST /todos returns 201"]}],"out_of_scope":["UI"]}'
    with patch("app.agents.a2a_servers.product_manager_server.Runner") as mock_runner, \
         patch("app.agents.a2a_servers.product_manager_server.reflect_on_output", new=AsyncMock(return_value=pm_json)), \
         patch("app.agents.a2a_servers.product_manager_server.get_vector_store") as mock_vs:
        mock_result = MagicMock()
        mock_result.final_output = pm_json
        mock_runner.run = AsyncMock(return_value=mock_result)
        mock_store = MagicMock()
        mock_store.query = AsyncMock(return_value=[])
        mock_store.add = AsyncMock()
        mock_vs.return_value = mock_store
        from fastapi.testclient import TestClient
        from app.agents.a2a_servers.product_manager_server import _app
        client = TestClient(_app)
        resp = client.post("/", json={"message": "Build a todo app", "run_id": "test-run-pm"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["agent"] == "product_manager"
        assert "requirements" in data
        assert data["requirements"]["overview"] == "Todo API"
        assert len(data["requirements"]["user_stories"]) == 1
