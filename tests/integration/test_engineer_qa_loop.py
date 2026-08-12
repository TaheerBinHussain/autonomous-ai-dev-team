"""
tests/integration/test_engineer_qa_loop.py

Verifies the Engineer⇔QA negotiation loop:
- At least one failure→fix round occurs
- The 3-round cap is enforced
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from app.models.agent_schemas import CodeArtifact, CodeFile


@pytest.mark.asyncio
async def test_qa_engineer_one_failure_then_pass(run_id, all_agents_up):
    """QA fails on round 1, passes on round 2 after Engineer fixes."""
    call_count = 0
    qa_responses = [
        {
            "test_result": {
                "run_id": run_id,
                "passed": False,
                "test_cases": [],
                "passed_count": 0,
                "failed_count": 1,
                "error_output": "AssertionError",
                "summary": "1 failed",
                "round_num": 1,
            }
        },
        {
            "test_result": {
                "run_id": run_id,
                "passed": True,
                "test_cases": [],
                "passed_count": 1,
                "failed_count": 0,
                "error_output": None,
                "summary": "1 passed",
                "round_num": 2,
            }
        },
    ]

    async def mock_send(**kwargs):
        nonlocal call_count
        target = kwargs.get("target_agent", "")
        if target == "qa":
            resp = qa_responses[min(call_count, len(qa_responses) - 1)]
            call_count += 1
            return resp
        elif target == "engineer":
            return {
                "code": {
                    "run_id": run_id,
                    "files": [{"path": "main.py", "content": "# fixed", "language": "python"}],
                    "summary": "Fixed",
                    "revision": 2,
                    "dependencies": [],
                    "notes": "",
                }
            }
        return {}

    code = CodeArtifact(
        run_id=run_id, files=[CodeFile(path="main.py", content="x=1", language="python")], summary="Initial", revision=1
    )
    with patch("app.agents.orchestrator_graph.send_to_agent", side_effect=mock_send):
        from app.agents.orchestrator_graph import node_qa

        state = {
            "run_id": run_id,
            "project_id": None,
            "original_request": "Test",
            "start_time": 0.0,
            "code": code,
            "requirements": None,
            "errors": [],
            "negotiation_logs": [],
            "fatal_error": None,
        }
        result = await node_qa(state)

    assert result["test_result"].passed is True
    neg = result["negotiation_logs"][-1]
    assert neg.loop_type == "engineer_qa"
    assert neg.rounds_completed >= 2


@pytest.mark.asyncio
async def test_qa_cap_at_3_rounds(run_id, all_agents_up):
    """QA loop caps at 3 rounds when always failing."""

    async def always_fail(**kwargs):
        target = kwargs.get("target_agent", "")
        round_num = kwargs.get("round_num", 1)
        if target == "qa":
            return {
                "test_result": {
                    "run_id": run_id,
                    "passed": False,
                    "test_cases": [],
                    "passed_count": 0,
                    "failed_count": 1,
                    "error_output": "Error",
                    "summary": "Failed",
                    "round_num": round_num,
                }
            }
        elif target == "engineer":
            return {
                "code": {
                    "run_id": run_id,
                    "files": [{"path": "main.py", "content": "# bad", "language": "python"}],
                    "summary": "Still broken",
                    "revision": round_num,
                    "dependencies": [],
                    "notes": "",
                }
            }
        return {}

    code = CodeArtifact(
        run_id=run_id,
        files=[CodeFile(path="main.py", content="bad code", language="python")],
        summary="Broken",
        revision=1,
    )
    with patch("app.agents.orchestrator_graph.send_to_agent", side_effect=always_fail):
        from app.agents.orchestrator_graph import node_qa

        state = {
            "run_id": run_id,
            "project_id": None,
            "original_request": "Test",
            "start_time": 0.0,
            "code": code,
            "requirements": None,
            "errors": [],
            "negotiation_logs": [],
            "fatal_error": None,
        }
        result = await node_qa(state)

    neg = result["negotiation_logs"][-1]
    assert neg.rounds_completed == 3
    assert neg.capped is True
    assert neg.final_approved is False
