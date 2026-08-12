"""
tests/unit/test_qa.py — Unit tests for QA agent.
LLM is mocked. Subprocess is mocked to avoid running real code.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.models.agent_schemas import TestCase, TestResult


@pytest.mark.asyncio
async def test_qa_returns_test_result_passed(mock_env_vars):
    test_result = TestResult(
        run_id="test-qa-1",
        passed=True,
        test_cases=[TestCase(name="test_basic", code="def test_basic(): assert 1==1", expected_outcome="pass")],
        passed_count=1,
        failed_count=0,
        summary="1 passed",
        round_num=1,
    )
    with (
        patch("app.agents.a2a_servers.qa_server.qa_agent") as mock_agent,
        patch("app.agents.a2a_servers.qa_server._run_tests_in_subprocess", return_value=(True, "1 PASSED")),
        patch("app.agents.a2a_servers.qa_server.get_vector_store") as mock_vs,
    ):
        mock_result = MagicMock()
        mock_result.data = test_result
        mock_agent.run = AsyncMock(return_value=mock_result)
        mock_store = MagicMock()
        mock_store.query = AsyncMock(return_value=[])
        mock_store.add = AsyncMock()
        mock_vs.return_value = mock_store
        from fastapi.testclient import TestClient

        from app.agents.a2a_servers.qa_server import _app

        client = TestClient(_app)
        resp = client.post(
            "/",
            json={
                "code": {
                    "files": [{"path": "main.py", "content": "x=1", "language": "python"}],
                    "summary": "Test",
                    "revision": 1,
                    "dependencies": [],
                    "notes": "",
                    "run_id": "test-qa-1",
                },
                "run_id": "test-qa-1",
                "round_num": 1,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["test_result"]["passed"] is True


@pytest.mark.asyncio
async def test_qa_no_eval_exec(mock_env_vars):
    """QA agent never uses eval() or exec() — it uses subprocess."""
    import inspect

    import app.agents.a2a_servers.qa_server as qa_mod

    source = inspect.getsource(qa_mod)
    assert "eval(" not in source
    assert "exec(" not in source
    assert "subprocess.run" in source
