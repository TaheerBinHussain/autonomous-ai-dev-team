"""
tests/unit/test_devops.py — Unit tests for DevOps agent.
LLM is mocked.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.models.agent_schemas import DeploymentPlan, DeploymentStep


@pytest.mark.asyncio
async def test_devops_returns_deployment_plan(mock_env_vars):
    plan = DeploymentPlan(
        run_id="test-devops-1",
        platform="render.com free tier",
        steps=[DeploymentStep(order=1, description="Push to GitHub", command="git push origin main")],
    )
    with (
        patch("app.agents.a2a_servers.devops_server.devops_agent") as mock_agent,
        patch("app.agents.a2a_servers.devops_server.get_vector_store") as mock_vs,
    ):
        mock_result = MagicMock()
        mock_result.data = plan
        mock_agent.run = AsyncMock(return_value=mock_result)
        mock_store = MagicMock()
        mock_store.query = AsyncMock(return_value=[])
        mock_store.add = AsyncMock()
        mock_vs.return_value = mock_store
        from fastapi.testclient import TestClient

        from app.agents.a2a_servers.devops_server import _app

        client = TestClient(_app)
        resp = client.post(
            "/",
            json={
                "code": {
                    "summary": "Todo API",
                    "files": [],
                    "revision": 1,
                    "dependencies": [],
                    "notes": "",
                    "run_id": "test-devops-1",
                },
                "run_id": "test-devops-1",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["agent"] == "devops"
        assert "deployment_plan" in data
        assert len(data["deployment_plan"]["steps"]) >= 1
