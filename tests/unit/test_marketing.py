"""
tests/unit/test_marketing.py — Unit tests for Marketing agent.
LLM is mocked.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.mark.asyncio
async def test_marketing_returns_copy(mock_env_vars):
    copy_json = '{"headline":"Ship Faster","tagline":"AI builds it for you","feature_bullets":["Instant code","Auto tests"],"cta":"Try Now","target_audience":"Developers"}'
    with (
        patch("app.agents.a2a_servers.marketing_server.marketing_agent") as mock_agent,
        patch("app.agents.a2a_servers.marketing_server.reflect_on_output", new=AsyncMock(return_value=copy_json)),
        patch("app.agents.a2a_servers.marketing_server.get_vector_store") as mock_vs,
    ):
        mock_resp = MagicMock()
        mock_resp.content = copy_json
        mock_agent.run = MagicMock(return_value=mock_resp)
        mock_store = MagicMock()
        mock_store.query = AsyncMock(return_value=[])
        mock_store.add = AsyncMock()
        mock_vs.return_value = mock_store
        from fastapi.testclient import TestClient

        from app.agents.a2a_servers.marketing_server import _app

        client = TestClient(_app)
        resp = client.post(
            "/", json={"requirements": {"overview": "Todo app", "user_stories": []}, "run_id": "test-mkt-1"}
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["agent"] == "marketing"
        assert data["marketing_copy"]["headline"] == "Ship Faster"
