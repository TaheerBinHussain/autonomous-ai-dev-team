"""
tests/unit/test_engineer.py — Unit tests for Engineer agent.
LLM is mocked.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.mark.asyncio
async def test_engineer_returns_code(mock_env_vars):
    code_json = '{"files":[{"path":"main.py","content":"print(\\"hello\\")","language":"python"}],"summary":"Hello world","dependencies":[],"notes":""}'
    with (
        patch("app.agents.a2a_servers.engineer_server.Crew") as mock_crew_cls,
        patch("app.agents.a2a_servers.engineer_server.get_vector_store") as mock_vs,
    ):
        mock_crew = MagicMock()
        mock_crew.kickoff_async = AsyncMock(return_value=code_json)
        mock_crew_cls.return_value = mock_crew
        mock_store = MagicMock()
        mock_store.query = AsyncMock(return_value=[])
        mock_store.add = AsyncMock()
        mock_vs.return_value = mock_store
        from fastapi.testclient import TestClient

        from app.agents.a2a_servers.engineer_server import _app

        client = TestClient(_app)
        resp = client.post(
            "/",
            json={
                "requirements": {"overview": "Todo app", "user_stories": []},
                "tech_plan": {},
                "run_id": "test-eng-1",
                "original_request": "Build a todo app",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["agent"] == "engineer"
        assert "code" in data
        assert len(data["code"]["files"]) == 1
