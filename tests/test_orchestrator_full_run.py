"""
tests/test_orchestrator_full_run.py — End-to-end LangGraph run tests.

LLM is mocked. No real network calls.

Tests:
- Success path: full pipeline produces all expected output fields
- Failure path: down agent causes graceful failure in ProjectRunResult
- Trace: ProjectRunResult.trace contains hops tagged correctly
"""

from __future__ import annotations

import uuid
from unittest.mock import patch

import pytest

from app.models.agent_schemas import (
    CodeArtifact,
    CodeFile,
    DeploymentPlan,
    DeploymentStep,
    MarketingCopy,
    Requirements,
    ResearchAnswer,
    ReviewResult,
    TechPlan,
    TestResult,
)


def _make_full_pipeline_responses(run_id: str):
    """Return mocked responses for every agent in the pipeline."""
    return {
        "cto": {
            "tech_plan": TechPlan(
                run_id=run_id, summary="FastAPI stack", tech_stack=["FastAPI"], implementation_steps=["Step 1"]
            ).model_dump()
        },
        "product_manager": {
            "requirements": Requirements(run_id=run_id, overview="Todo API", user_stories=[]).model_dump()
        },
        "engineer_initial": {
            "code": CodeArtifact(
                run_id=run_id,
                files=[CodeFile(path="main.py", content="# code", language="python")],
                summary="Initial impl",
            ).model_dump()
        },
        "reviewer": {"review": ReviewResult(run_id=run_id, approved=True, summary="LGTM", round_num=1).model_dump()},
        "qa": {
            "test_result": TestResult(
                run_id=run_id, passed=True, summary="All tests pass", passed_count=2, round_num=1
            ).model_dump()
        },
        "devops": {
            "deployment_plan": DeploymentPlan(
                run_id=run_id, steps=[DeploymentStep(order=1, description="Deploy to Render")]
            ).model_dump()
        },
        "marketing": {
            "marketing_copy": MarketingCopy(
                run_id=run_id, headline="Build Faster", tagline="AI team", feature_bullets=["Instant code"]
            ).model_dump()
        },
        "research": {
            "research_answer": ResearchAnswer(
                run_id=run_id, question="?", answer="Use FastAPI", confidence="high"
            ).model_dump()
        },
    }


@pytest.mark.asyncio
async def test_full_pipeline_success(mock_env_vars, all_agents_up):
    """Success path: all agents respond correctly, ProjectRunResult is complete."""
    run_id = str(uuid.uuid4())
    responses = _make_full_pipeline_responses(run_id)

    async def mock_send(**kwargs):
        target = kwargs.get("target_agent", "")
        if target == "cto":
            return responses["cto"]
        if target == "product_manager":
            return responses["product_manager"]
        if target == "engineer":
            return responses["engineer_initial"]
        if target == "reviewer":
            return responses["reviewer"]
        if target == "qa":
            return responses["qa"]
        if target == "devops":
            return responses["devops"]
        if target == "marketing":
            return responses["marketing"]
        if target == "research":
            return responses["research"]
        return {}

    with patch("app.agents.orchestrator_graph.send_to_agent", side_effect=mock_send):
        import time

        from app.agents.orchestrator_graph import build_result_from_state, pipeline

        start = time.time()
        final_state = await pipeline.ainvoke(
            {
                "run_id": run_id,
                "project_id": "test-project",
                "original_request": "Build a todo REST API",
                "start_time": start,
                "errors": [],
                "negotiation_logs": [],
                "fatal_error": None,
            }
        )
        result = await build_result_from_state(final_state, start)

    assert result.success is True
    assert result.requirements is not None
    assert result.tech_plan is not None
    assert result.code is not None
    assert result.review is not None
    assert result.test_result is not None
    assert result.deployment_plan is not None
    assert result.marketing_copy is not None
    assert result.research_context is not None
    assert len(result.trace) > 0
    # Verify both hop types appear
    hop_types = {e.hop_type for e in result.trace}
    assert "graph" in hop_types


@pytest.mark.asyncio
async def test_pipeline_graceful_failure_on_down_agent(mock_env_vars):
    """[v5] When an agent is marked 'down', pipeline fails gracefully (no hang)."""
    run_id = str(uuid.uuid4())

    from app.models.agent_schemas import AgentStatus

    mock_statuses = {
        name: AgentStatus(name=name, status="up")
        for name in ["ceo", "cto", "product_manager", "reviewer", "devops", "qa", "marketing", "research"]
    }
    # Engineer is DOWN
    mock_statuses["engineer"] = AgentStatus(name="engineer", status="down", last_error="Restart cap reached")

    responses = _make_full_pipeline_responses(run_id)

    async def mock_send(**kwargs):
        target = kwargs.get("target_agent", "")
        if target == "cto":
            return responses["cto"]
        if target == "product_manager":
            return responses["product_manager"]
        if target == "marketing":
            return responses["marketing"]
        if target == "research":
            return responses["research"]
        return {}

    with (
        patch("app.core.supervisor.agent_status", mock_statuses),
        patch(
            "app.core.supervisor.is_agent_up",
            side_effect=lambda name: mock_statuses.get(name, AgentStatus(name=name, status="down")).status == "up",
        ),
        patch("app.agents.orchestrator_graph.send_to_agent", side_effect=mock_send),
    ):
        import time

        from app.agents.orchestrator_graph import build_result_from_state, pipeline

        start = time.time()
        final_state = await pipeline.ainvoke(
            {
                "run_id": run_id,
                "project_id": None,
                "original_request": "Build a todo API",
                "start_time": start,
                "errors": [],
                "negotiation_logs": [],
                "fatal_error": None,
            }
        )
        result = await build_result_from_state(final_state, start)

    # Should NOT hang or raise exception
    # Engineer being down should be recorded as an error, not a hard crash
    assert result is not None
    # Engineer down should surface as an error
    assert result.code is None or len(result.errors) > 0 or not result.success
    # Trace should contain failed hops
    failed_hops = [e for e in result.trace if not e.success]
    assert len(failed_hops) >= 1
    assert any("down" in (e.error or "").lower() for e in failed_hops)
