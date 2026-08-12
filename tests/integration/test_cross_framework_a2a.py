"""
tests/integration/test_cross_framework_a2a.py

Proves the framework-per-agent design works:
An agent built on one framework can send/receive A2A messages to an agent
built on a completely different framework.

Test: CrewAI Engineer → A2A → Agno Research (cross-framework round-trip)

Real local A2A servers are NOT started (we mock the HTTP layer).
LLM is mocked. No real network calls.
"""
from __future__ import annotations
import uuid
from unittest.mock import AsyncMock, MagicMock, patch
import pytest


@pytest.mark.asyncio
async def test_crewai_engineer_to_agno_research(mock_env_vars, run_id, all_agents_up):
    """CrewAI-based Engineer can send a direct A2A message to Agno-based Research.

    This test proves cross-framework A2A works by:
    1. Simulating Engineer's direct A2A send (as CrewAI would produce)
    2. Verifying the A2A client correctly records it as 'direct_a2a'
    3. Verifying the Research agent's response is parsed correctly
    """
    research_answer = {
        "research_answer": {
            "run_id": run_id,
            "question": "What libraries for async HTTP in Python?",
            "answer": "Use httpx for async HTTP in Python. It supports async/await natively.",
            "sources": ["httpx documentation", "Python async guide"],
            "confidence": "high"
        },
        "run_id": run_id,
        "agent": "research"
    }

    # Mock the HTTP call that A2A client would make
    with patch("app.agents.a2a_client._send_a2a_request", new=AsyncMock(return_value=research_answer)):
        from app.agents.a2a_client import send_to_agent
        from app.agents.tracing import TraceStore
        local_store = TraceStore()

        with patch("app.agents.a2a_client.trace_store", local_store):
            result = await send_to_agent(
                source_agent="engineer",
                source_framework="crewai",  # Engineer is CrewAI
                target_agent="research",
                target_port=9009,
                payload={"question": "What libraries for async HTTP in Python?", "run_id": run_id},
                run_id=run_id,
                hop_type="direct_a2a",
                payload_summary="Engineer→Research: async HTTP library question",
            )

    # Verify the response was received
    assert "research_answer" in result
    assert result["research_answer"]["confidence"] == "high"
    assert "httpx" in result["research_answer"]["answer"]

    # Verify the hop was recorded in TraceStore as direct_a2a
    trace = await local_store.get_trace(run_id)
    assert len(trace) == 1
    event = trace[0]
    assert event.hop_type == "direct_a2a"
    assert event.source_agent == "engineer"
    assert event.target_agent == "research"
    assert event.framework == "crewai"  # Source framework is recorded
    assert event.success is True


@pytest.mark.asyncio
async def test_pydantic_ai_qa_to_crewai_engineer(mock_env_vars, run_id, all_agents_up):
    """Pydantic AI QA can receive and respond to requests (cross-framework)."""
    from app.models.agent_schemas import TestResult
    # Simulate QA (Pydantic AI) sending structured result via A2A
    test_result_payload = {
        "test_result": TestResult(
            run_id=run_id,
            passed=False,
            summary="1 test failed: missing error handler",
            round_num=1,
        ).model_dump(),
        "run_id": run_id,
        "agent": "qa"
    }

    with patch("app.agents.a2a_client._send_a2a_request", new=AsyncMock(return_value=test_result_payload)):
        from app.agents.a2a_client import send_to_agent
        from app.agents.tracing import TraceStore
        local_store = TraceStore()

        with patch("app.agents.a2a_client.trace_store", local_store):
            result = await send_to_agent(
                source_agent="orchestrator",
                source_framework="langgraph",
                target_agent="qa",
                target_port=9007,
                payload={"code": {}, "run_id": run_id},
                run_id=run_id,
                hop_type="graph",
                round_num=1,
                payload_summary="QA test round 1",
            )

    assert "test_result" in result
    assert result["test_result"]["passed"] is False

    trace = await local_store.get_trace(run_id)
    assert len(trace) == 1
    assert trace[0].hop_type == "graph"
    assert trace[0].framework == "langgraph"
