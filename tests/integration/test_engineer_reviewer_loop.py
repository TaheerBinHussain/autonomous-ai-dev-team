"""
tests/integration/test_engineer_reviewer_loop.py

Verifies the Engineer⇔Reviewer negotiation loop:
- At least one rejection→revision round occurs (simulating real rejected→revised)
- The 3-round cap is enforced
- Loop terminates even when reviewer always rejects

Real local A2A servers are NOT started (integration mocks the A2A client).
LLM is mocked.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest


@pytest.mark.asyncio
async def test_engineer_reviewer_one_rejection_then_approval(run_id, all_agents_up):
    """Engineer gets rejected on round 1, approved on round 2 — shows negotiate-and-revise."""
    round_responses = [
        # Round 1: rejected
        {
            "review": {
                "run_id": run_id,
                "approved": False,
                "issues": [{"severity": "major", "description": "Missing error handling"}],
                "summary": "Needs work",
                "round_num": 1,
            }
        },
        # Round 2: approved
        {"review": {"run_id": run_id, "approved": True, "issues": [], "summary": "LGTM", "round_num": 2}},
    ]
    call_count = 0

    async def mock_send_to_agent(**kwargs):
        nonlocal call_count
        target = kwargs.get("target_agent", "")
        if target == "reviewer":
            resp = round_responses[min(call_count, len(round_responses) - 1)]
            call_count += 1
            return resp
        elif target == "engineer":
            return {
                "code": {
                    "run_id": run_id,
                    "files": [{"path": "main.py", "content": "# revised", "language": "python"}],
                    "summary": "Revised",
                    "revision": 2,
                    "dependencies": [],
                    "notes": "",
                }
            }
        elif target == "research":
            return {
                "research_answer": {
                    "run_id": run_id,
                    "question": "?",
                    "answer": "Use FastAPI",
                    "sources": [],
                    "confidence": "high",
                }
            }
        return {}

    with patch("app.agents.orchestrator_graph.send_to_agent", side_effect=mock_send_to_agent):
        from app.agents.orchestrator_graph import node_engineer

        state = {
            "run_id": run_id,
            "project_id": None,
            "original_request": "Build a todo API",
            "start_time": 0.0,
            "requirements": None,
            "tech_plan": None,
            "code": None,
            "review": None,
            "errors": [],
            "negotiation_logs": [],
            "fatal_error": None,
        }
        result = await node_engineer(state)

    assert result["review"] is not None
    assert result["review"].approved is True
    # Should have had at least one rejection→revision
    assert len(result["negotiation_logs"]) >= 1
    neg = result["negotiation_logs"][-1]
    assert neg.loop_type == "engineer_reviewer"
    assert neg.rounds_completed >= 2
    assert neg.final_approved is True


@pytest.mark.asyncio
async def test_engineer_reviewer_cap_at_3_rounds(run_id, all_agents_up):
    """Loop caps at 3 rounds even if reviewer always rejects."""

    async def mock_send_always_reject(**kwargs):
        target = kwargs.get("target_agent", "")
        round_num = kwargs.get("round_num", 1)
        if target == "reviewer":
            return {
                "review": {
                    "run_id": run_id,
                    "approved": False,
                    "issues": [{"severity": "critical", "description": "Never good"}],
                    "summary": "Still needs work",
                    "round_num": round_num,
                }
            }
        elif target == "engineer":
            return {
                "code": {
                    "run_id": run_id,
                    "files": [{"path": "main.py", "content": "# attempt", "language": "python"}],
                    "summary": "Revised",
                    "revision": round_num,
                    "dependencies": [],
                    "notes": "",
                }
            }
        elif target == "research":
            return {
                "research_answer": {
                    "run_id": run_id,
                    "question": "?",
                    "answer": "N/A",
                    "sources": [],
                    "confidence": "low",
                }
            }
        return {}

    with patch("app.agents.orchestrator_graph.send_to_agent", side_effect=mock_send_always_reject):
        from app.agents.orchestrator_graph import node_engineer

        state = {
            "run_id": run_id,
            "project_id": None,
            "original_request": "Test",
            "start_time": 0.0,
            "requirements": None,
            "tech_plan": None,
            "code": None,
            "review": None,
            "errors": [],
            "negotiation_logs": [],
            "fatal_error": None,
        }
        result = await node_engineer(state)

    neg = result["negotiation_logs"][-1]
    # Cap must be reached: exactly 3 rounds, not approved
    assert neg.rounds_completed == 3
    assert neg.capped is True
    assert neg.final_approved is False
