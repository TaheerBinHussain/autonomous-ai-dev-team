"""
tests/unit/test_reviewer.py — Unit tests for Reviewer agent.
LLM is mocked.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.mark.asyncio
async def test_reviewer_returns_review_approved(mock_env_vars):
    review_json = '{"approved":true,"issues":[],"summary":"Code looks good"}'
    with (
        patch("app.agents.a2a_servers.reviewer_server.Crew") as mock_crew_cls,
        patch("app.agents.a2a_servers.reviewer_server.reflect_on_output", new=AsyncMock(return_value=review_json)),
        patch("app.agents.a2a_servers.reviewer_server.get_vector_store") as mock_vs,
    ):
        mock_crew = MagicMock()
        mock_crew.kickoff_async = AsyncMock(return_value=review_json)
        mock_crew_cls.return_value = mock_crew
        mock_store = MagicMock()
        mock_store.query = AsyncMock(return_value=[])
        mock_store.add = AsyncMock()
        mock_vs.return_value = mock_store
        from fastapi.testclient import TestClient

        from app.agents.a2a_servers.reviewer_server import _app

        client = TestClient(_app)
        code = {
            "files": [{"path": "main.py", "content": "print('hi')", "language": "python"}],
            "summary": "Hello",
            "revision": 1,
            "dependencies": [],
            "notes": "",
            "run_id": "test-rev-1",
        }
        resp = client.post("/", json={"code": code, "run_id": "test-rev-1", "round_num": 1})
        assert resp.status_code == 200
        data = resp.json()
        assert data["review"]["approved"] is True


@pytest.mark.asyncio
async def test_reviewer_returns_review_rejected(mock_env_vars):
    review_json = '{"approved":false,"issues":[{"severity":"critical","description":"No error handling"}],"summary":"Needs fixes"}'
    with (
        patch("app.agents.a2a_servers.reviewer_server.Crew") as mock_crew_cls,
        patch("app.agents.a2a_servers.reviewer_server.reflect_on_output", new=AsyncMock(return_value=review_json)),
        patch("app.agents.a2a_servers.reviewer_server.get_vector_store") as mock_vs,
    ):
        mock_crew = MagicMock()
        mock_crew.kickoff_async = AsyncMock(return_value=review_json)
        mock_crew_cls.return_value = mock_crew
        mock_store = MagicMock()
        mock_store.query = AsyncMock(return_value=[])
        mock_store.add = AsyncMock()
        mock_vs.return_value = mock_store
        from fastapi.testclient import TestClient

        from app.agents.a2a_servers.reviewer_server import _app

        client = TestClient(_app)
        code = {
            "files": [{"path": "main.py", "content": "x=1", "language": "python"}],
            "summary": "Minimal",
            "revision": 1,
            "dependencies": [],
            "notes": "",
            "run_id": "test-rev-2",
        }
        resp = client.post("/", json={"code": code, "run_id": "test-rev-2", "round_num": 1})
        assert resp.status_code == 200
        data = resp.json()
        assert data["review"]["approved"] is False
        assert len(data["review"]["issues"]) >= 1
