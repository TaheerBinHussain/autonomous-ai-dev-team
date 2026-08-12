"""
tests/unit/test_research.py — Unit tests for Research agent.
LLM is mocked.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.mark.asyncio
async def test_research_answers_question(mock_env_vars):
    answer_json = '{"answer":"Use httpx for async HTTP","sources":["httpx docs"],"confidence":"high"}'
    with (
        patch("app.agents.a2a_servers.research_server.research_agent") as mock_agent,
        patch("app.agents.a2a_servers.research_server.reflect_on_output", new=AsyncMock(return_value=answer_json)),
        patch("app.agents.a2a_servers.research_server.get_vector_store") as mock_vs,
    ):
        mock_resp = MagicMock()
        mock_resp.content = answer_json
        mock_agent.run = MagicMock(return_value=mock_resp)
        mock_store = MagicMock()
        mock_store.query = AsyncMock(return_value=[])
        mock_store.add = AsyncMock()
        mock_vs.return_value = mock_store
        from fastapi.testclient import TestClient

        from app.agents.a2a_servers.research_server import _app

        client = TestClient(_app)
        resp = client.post("/", json={"question": "What HTTP client for async Python?", "run_id": "test-res-1"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["agent"] == "research"
        assert data["research_answer"]["confidence"] == "high"
