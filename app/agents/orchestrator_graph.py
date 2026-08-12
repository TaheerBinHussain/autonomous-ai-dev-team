"""
app/agents/orchestrator_graph.py — LangGraph StateGraph orchestrator.

THIS is the routing logic. Agents decide content; this graph decides flow.
No LLM is involved in routing decisions (Rule spec: "Do not let any agent's
routing decision be made by an LLM").

Pipeline (Rule 6 from spec):
  CEO → [CTO ‖ PM] (parallel)
      → PM produces Requirements
      → CTO produces TechPlan
      → Engineer implements (negotiates Reviewer, capped 3 rounds)
      → QA tests (negotiates Engineer on failures, capped 3 rounds)
      → DevOps prepares deployment
      → [Marketing ‖ Research] (parallel)
      → CEO/Reporter compiles ProjectRunResult

Every graph-driven node records a "graph" hop in TraceStore [v5].
Every node checks agent_status before routing to a target agent [v5 Rule 18].
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from app.agents.a2a_client import A2ADownError, A2AError, send_to_agent
from app.agents.tracing import trace_store
from app.core import supervisor
from app.core.config import settings
from app.core.logging import get_logger
from app.models.agent_schemas import (
    CodeArtifact,
    DeploymentPlan,
    MarketingCopy,
    NegotiationRecord,
    ProjectRunResult,
    Requirements,
    ResearchAnswer,
    ReviewResult,
    TechPlan,
    TestResult,
    TraceEvent,
)

logger = get_logger(__name__)


def _to_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if isinstance(obj, dict):
        return obj
    return {}


# ── State ─────────────────────────────────────────────────────────────────────


class PipelineState(TypedDict):
    """LangGraph state passed between nodes."""

    run_id: str
    project_id: str | None
    original_request: str
    start_time: float

    requirements: Requirements | None
    tech_plan: TechPlan | None
    code: CodeArtifact | None
    review: ReviewResult | None
    test_result: TestResult | None
    deployment_plan: DeploymentPlan | None
    marketing_copy: MarketingCopy | None
    research_context: ResearchAnswer | None

    negotiation_logs: list[NegotiationRecord]
    errors: list[str]  # Non-fatal errors accumulated during the run
    fatal_error: str | None  # If set, pipeline aborts to final node


# ── Helpers ───────────────────────────────────────────────────────────────────


async def _record_graph_hop(
    run_id: str,
    source: str,
    target: str,
    target_framework: str,
    payload_summary: str,
    success: bool = True,
    error: str | None = None,
) -> None:
    """Record a graph-driven hop in TraceStore."""
    event = TraceEvent(
        run_id=run_id,
        source_agent=source,
        target_agent=target,
        framework="langgraph",
        timestamp=datetime.now(timezone.utc),
        hop_type="graph",
        success=success,
        payload_summary=payload_summary,
        error=error,
    )
    await trace_store.record(event)


async def _check_agent_available(agent_name: str, run_id: str) -> str | None:
    """Return None if agent is up, or an error string if it's down."""
    if not supervisor.is_agent_up(agent_name):
        err = f"Agent '{agent_name}' is down (marked by supervisor after restart cap)"
        await _record_graph_hop(
            run_id=run_id,
            source="orchestrator",
            target=agent_name,
            target_framework="unknown",
            payload_summary=f"BLOCKED: {agent_name} is down",
            success=False,
            error=err,
        )
        return err
    return None


# ── Agent port / framework mapping ───────────────────────────────────────────

_AGENT_META: dict[str, dict[str, Any]] = {
    "ceo": {"port": settings.ceo_port, "framework": "openai_agents"},
    "cto": {"port": settings.cto_port, "framework": "openai_agents"},
    "product_manager": {"port": settings.pm_port, "framework": "openai_agents"},
    "engineer": {"port": settings.engineer_port, "framework": "crewai"},
    "reviewer": {"port": settings.reviewer_port, "framework": "crewai"},
    "devops": {"port": settings.devops_port, "framework": "pydantic_ai"},
    "qa": {"port": settings.qa_port, "framework": "pydantic_ai"},
    "marketing": {"port": settings.marketing_port, "framework": "agno"},
    "research": {"port": settings.research_port, "framework": "agno"},
}


# ── Node implementations ──────────────────────────────────────────────────────


async def node_ceo_receive(state: PipelineState) -> PipelineState:
    """CEO node: receives the initial request and logs the start."""
    run_id = state["run_id"]
    logger.info("pipeline_start", run_id=run_id, request=state["original_request"][:100])
    await _record_graph_hop(
        run_id=run_id,
        source="api",
        target="ceo",
        target_framework="openai_agents",
        payload_summary=f"Initial request: {state['original_request'][:80]}",
    )
    return {**state, "errors": [], "negotiation_logs": []}


async def node_parallel_cto_pm(state: PipelineState) -> PipelineState:
    """Parallel node: CEO delegates to CTO and PM simultaneously."""
    run_id = state["run_id"]

    # Check both agents available
    for agent in ["cto", "product_manager"]:
        if err := await _check_agent_available(agent, run_id):
            return {**state, "fatal_error": err}

    import asyncio

    # Send to both in parallel
    async def call_cto() -> dict[str, Any]:
        await _record_graph_hop(
            run_id=run_id,
            source="ceo",
            target="cto",
            target_framework="openai_agents",
            payload_summary="Requesting technical plan",
        )
        return await send_to_agent(
            source_agent="ceo",
            source_framework="openai_agents",
            target_agent="cto",
            target_port=settings.cto_port,
            payload={"message": state["original_request"], "run_id": run_id, "project_id": state.get("project_id")},
            run_id=run_id,
            hop_type="graph",
            payload_summary="Requesting TechPlan",
        )

    async def call_pm() -> dict[str, Any]:
        await _record_graph_hop(
            run_id=run_id,
            source="ceo",
            target="product_manager",
            target_framework="openai_agents",
            payload_summary="Requesting requirements",
        )
        return await send_to_agent(
            source_agent="ceo",
            source_framework="openai_agents",
            target_agent="product_manager",
            target_port=settings.pm_port,
            payload={"message": state["original_request"], "run_id": run_id, "project_id": state.get("project_id")},
            run_id=run_id,
            hop_type="graph",
            payload_summary="Requesting Requirements",
        )

    try:
        cto_resp, pm_resp = await asyncio.gather(call_cto(), call_pm())
        tech_plan = TechPlan(**cto_resp["tech_plan"]) if "tech_plan" in cto_resp else None
        requirements = Requirements(**pm_resp["requirements"]) if "requirements" in pm_resp else None
        return {**state, "tech_plan": tech_plan, "requirements": requirements}
    except (A2AError, A2ADownError) as e:
        errors = list(state.get("errors", []))
        errors.append(str(e))
        return {**state, "errors": errors, "fatal_error": str(e)}


async def node_engineer(state: PipelineState) -> PipelineState:
    """Engineer node: writes code and negotiates with Reviewer (max 3 rounds)."""
    run_id = state["run_id"]
    MAX_ROUNDS = 3

    if err := await _check_agent_available("engineer", run_id):
        return {**state, "errors": [*state.get("errors", []), err]}

    # Initial code generation
    await _record_graph_hop(
        run_id=run_id,
        source="orchestrator",
        target="engineer",
        target_framework="crewai",
        payload_summary="Requesting initial code implementation",
    )
    try:
        eng_resp = await send_to_agent(
            source_agent="orchestrator",
            source_framework="langgraph",
            target_agent="engineer",
            target_port=settings.engineer_port,
            payload={
                "original_request": state.get("original_request", ""),
                "requirements": _to_dict(state.get("requirements")),
                "tech_plan": _to_dict(state.get("tech_plan")),
                "run_id": run_id,
                "project_id": state.get("project_id"),
            },
            run_id=run_id,
            hop_type="graph",
            payload_summary="Initial code generation",
        )
    except A2AError as e:
        return {**state, "errors": [*state.get("errors", []), str(e)]}

    code = CodeArtifact(**eng_resp["code"]) if "code" in eng_resp else None
    if not code:
        return {**state, "errors": [*state.get("errors", []), "Engineer returned no code"]}

    # Engineer↔Reviewer negotiation loop
    negotiation_log = NegotiationRecord(
        loop_type="engineer_reviewer",
        rounds_completed=0,
        capped=False,
        final_approved=False,
    )
    review: ReviewResult | None = None

    for round_num in range(1, MAX_ROUNDS + 1):
        if err := await _check_agent_available("reviewer", run_id):
            break

        await _record_graph_hop(
            run_id=run_id,
            source="orchestrator",
            target="reviewer",
            target_framework="crewai",
            payload_summary=f"Review round {round_num}",
        )
        try:
            rev_resp = await send_to_agent(
                source_agent="engineer",
                source_framework="crewai",
                target_agent="reviewer",
                target_port=settings.reviewer_port,
                payload={
                    "code": code.model_dump(),
                    "run_id": run_id,
                    "round_num": round_num,
                },
                run_id=run_id,
                hop_type="graph",
                round_num=round_num,
                payload_summary=f"Code review round {round_num}",
            )
        except A2AError as e:
            state["errors"].append(str(e))  # type: ignore[index]
            break

        review = ReviewResult(**rev_resp["review"]) if "review" in rev_resp else None
        negotiation_log = NegotiationRecord(
            loop_type="engineer_reviewer",
            rounds_completed=round_num,
            capped=(round_num == MAX_ROUNDS and review is not None and not review.approved),
            final_approved=review.approved if review else False,
        )

        if review and review.approved:
            logger.info("reviewer_approved", run_id=run_id, round=round_num)
            break

        if round_num < MAX_ROUNDS:
            # Engineer revises based on feedback
            await _record_graph_hop(
                run_id=run_id,
                source="orchestrator",
                target="engineer",
                target_framework="crewai",
                payload_summary=f"Revision round {round_num}",
            )
            try:
                rev_eng_resp = await send_to_agent(
                    source_agent="reviewer",
                    source_framework="crewai",
                    target_agent="engineer",
                    target_port=settings.engineer_port,
                    payload={
                        "original_request": state.get("original_request", ""),
                        "requirements": _to_dict(state.get("requirements")),
                        "tech_plan": _to_dict(state.get("tech_plan")),
                        "code": _to_dict(code),
                        "review": _to_dict(review),
                        "run_id": run_id,
                        "round_num": round_num,
                        "action": "revise",
                    },
                    run_id=run_id,
                    hop_type="graph",
                    round_num=round_num,
                    payload_summary=f"Engineer revision round {round_num}",
                )
                if "code" in rev_eng_resp:
                    code = CodeArtifact(**rev_eng_resp["code"])
            except A2AError as e:
                state["errors"].append(str(e))  # type: ignore[index]
                break
        else:
            logger.warning("reviewer_cap_hit", run_id=run_id, rounds=MAX_ROUNDS)

    neg_logs = list(state.get("negotiation_logs", []))
    neg_logs.append(negotiation_log)
    return {**state, "code": code, "review": review, "negotiation_logs": neg_logs}


async def node_qa(state: PipelineState) -> PipelineState:
    """QA node: tests code and negotiates with Engineer on failures (max 3 rounds)."""
    run_id = state["run_id"]
    MAX_ROUNDS = 3

    if not state.get("code"):
        return {**state, "errors": [*state.get("errors", []), "No code to test"]}

    if err := await _check_agent_available("qa", run_id):
        return {**state, "errors": [*state.get("errors", []), err]}

    await _record_graph_hop(
        run_id=run_id,
        source="orchestrator",
        target="qa",
        target_framework="pydantic_ai",
        payload_summary="Initial test run",
    )

    code = state["code"]
    test_result: TestResult | None = None
    negotiation_log = NegotiationRecord(
        loop_type="engineer_qa",
        rounds_completed=0,
        capped=False,
        final_approved=False,
    )

    for round_num in range(1, MAX_ROUNDS + 1):
        try:
            qa_resp = await send_to_agent(
                source_agent="orchestrator",
                source_framework="langgraph",
                target_agent="qa",
                target_port=settings.qa_port,
                payload={
                    "code": _to_dict(code),
                    "requirements": _to_dict(state.get("requirements")),
                    "run_id": run_id,
                    "round_num": round_num,
                },
                run_id=run_id,
                hop_type="graph",
                round_num=round_num,
                payload_summary=f"QA test round {round_num}",
            )
        except A2AError as e:
            state["errors"].append(str(e))  # type: ignore[index]
            break

        test_result = TestResult(**qa_resp["test_result"]) if "test_result" in qa_resp else None
        negotiation_log = NegotiationRecord(
            loop_type="engineer_qa",
            rounds_completed=round_num,
            capped=(round_num == MAX_ROUNDS and test_result is not None and not test_result.passed),
            final_approved=test_result.passed if test_result else False,
        )

        if test_result and test_result.passed:
            logger.info("qa_passed", run_id=run_id, round=round_num)
            break

        if round_num < MAX_ROUNDS and code:
            # Engineer fixes failures
            await _record_graph_hop(
                run_id=run_id,
                source="orchestrator",
                target="engineer",
                target_framework="crewai",
                payload_summary=f"QA fix round {round_num}",
            )
            try:
                if not supervisor.is_agent_up("engineer"):
                    break
                fix_resp = await send_to_agent(
                    source_agent="qa",
                    source_framework="pydantic_ai",
                    target_agent="engineer",
                    target_port=settings.engineer_port,
                    payload={
                        "original_request": state.get("original_request", ""),
                        "requirements": _to_dict(state.get("requirements")),
                        "code": _to_dict(code),
                        "test_result": _to_dict(test_result),
                        "run_id": run_id,
                        "round_num": round_num,
                        "action": "fix_tests",
                    },
                    run_id=run_id,
                    hop_type="graph",
                    round_num=round_num,
                    payload_summary=f"Engineer fixing QA failures round {round_num}",
                )
                if "code" in fix_resp:
                    code = CodeArtifact(**fix_resp["code"])
            except A2AError as e:
                state["errors"].append(str(e))  # type: ignore[index]
                break
        else:
            logger.warning("qa_cap_hit", run_id=run_id, rounds=MAX_ROUNDS)

    neg_logs = list(state.get("negotiation_logs", []))
    neg_logs.append(negotiation_log)
    return {**state, "code": code, "test_result": test_result, "negotiation_logs": neg_logs}


async def node_devops(state: PipelineState) -> PipelineState:
    """DevOps node: produces structured deployment plan."""
    run_id = state["run_id"]

    if err := await _check_agent_available("devops", run_id):
        return {**state, "errors": [*state.get("errors", []), err]}

    await _record_graph_hop(
        run_id=run_id,
        source="orchestrator",
        target="devops",
        target_framework="pydantic_ai",
        payload_summary="Requesting deployment plan",
    )
    try:
        resp = await send_to_agent(
            source_agent="orchestrator",
            source_framework="langgraph",
            target_agent="devops",
            target_port=settings.devops_port,
            payload={
                "code": _to_dict(state.get("code")),
                "tech_plan": _to_dict(state.get("tech_plan")),
                "test_result": _to_dict(state.get("test_result")),
                "run_id": run_id,
            },
            run_id=run_id,
            hop_type="graph",
            payload_summary="Requesting DeploymentPlan",
        )
        plan = DeploymentPlan(**resp["deployment_plan"]) if "deployment_plan" in resp else None
        return {**state, "deployment_plan": plan}
    except A2AError as e:
        return {**state, "errors": [*state.get("errors", []), str(e)]}


async def node_parallel_marketing_research(state: PipelineState) -> PipelineState:
    """Parallel node: marketing and research run simultaneously."""
    run_id = state["run_id"]
    import asyncio

    async def call_marketing() -> dict[str, Any]:
        if err := await _check_agent_available("marketing", run_id):
            return {"_error": err}
        await _record_graph_hop(
            run_id=run_id,
            source="orchestrator",
            target="marketing",
            target_framework="agno",
            payload_summary="Requesting marketing copy",
        )
        return await send_to_agent(
            source_agent="orchestrator",
            source_framework="langgraph",
            target_agent="marketing",
            target_port=settings.marketing_port,
            payload={
                "requirements": _to_dict(state.get("requirements")),
                "run_id": run_id,
                "project_id": state.get("project_id"),
            },
            run_id=run_id,
            hop_type="graph",
            payload_summary="Requesting MarketingCopy",
        )

    async def call_research() -> dict[str, Any]:
        if err := await _check_agent_available("research", run_id):
            return {"_error": err}
        await _record_graph_hop(
            run_id=run_id,
            source="orchestrator",
            target="research",
            target_framework="agno",
            payload_summary="Requesting research context",
        )
        return await send_to_agent(
            source_agent="orchestrator",
            source_framework="langgraph",
            target_agent="research",
            target_port=settings.research_port,
            payload={
                "question": f"Provide relevant technical context for: {state.get('original_request', '')}",
                "tech_plan": _to_dict(state.get("tech_plan")),
                "run_id": run_id,
            },
            run_id=run_id,
            hop_type="graph",
            payload_summary="Requesting ResearchAnswer",
        )

    mkt_resp, res_resp = await asyncio.gather(call_marketing(), call_research(), return_exceptions=True)

    marketing_copy: MarketingCopy | None = None
    research_context: ResearchAnswer | None = None
    errors = list(state.get("errors", []))

    if isinstance(mkt_resp, Exception):
        errors.append(f"Marketing failed: {mkt_resp}")
    elif isinstance(mkt_resp, dict) and "marketing_copy" in mkt_resp:
        marketing_copy = MarketingCopy(**mkt_resp["marketing_copy"])

    if isinstance(res_resp, Exception):
        errors.append(f"Research failed: {res_resp}")
    elif isinstance(res_resp, dict) and "research_answer" in res_resp:
        research_context = ResearchAnswer(**res_resp["research_answer"])

    return {
        **state,
        "marketing_copy": marketing_copy,
        "research_context": research_context,
        "errors": errors,
    }


async def node_ceo_compile(state: PipelineState) -> PipelineState:
    """CEO/Reporter node: compile final ProjectRunResult."""
    run_id = state["run_id"]
    await _record_graph_hop(
        run_id=run_id,
        source="orchestrator",
        target="ceo",
        target_framework="openai_agents",
        payload_summary="Compiling final ProjectRunResult",
    )
    return state  # Final result assembled in build_result_from_state()


# ── Graph assembly ─────────────────────────────────────────────────────────────


def build_pipeline_graph() -> Any:
    """Build and compile the LangGraph StateGraph."""
    graph = StateGraph(PipelineState)

    graph.add_node("ceo_receive", node_ceo_receive)
    graph.add_node("parallel_cto_pm", node_parallel_cto_pm)
    graph.add_node("engineer", node_engineer)
    graph.add_node("qa", node_qa)
    graph.add_node("devops", node_devops)
    graph.add_node("parallel_marketing_research", node_parallel_marketing_research)
    graph.add_node("ceo_compile", node_ceo_compile)

    graph.set_entry_point("ceo_receive")
    graph.add_edge("ceo_receive", "parallel_cto_pm")
    graph.add_edge("parallel_cto_pm", "engineer")
    graph.add_edge("engineer", "qa")
    graph.add_edge("qa", "devops")
    graph.add_edge("devops", "parallel_marketing_research")
    graph.add_edge("parallel_marketing_research", "ceo_compile")
    graph.add_edge("ceo_compile", END)

    return graph.compile()


# Module-level compiled graph — import this in routes_agents.py
pipeline = build_pipeline_graph()


async def build_result_from_state(state: PipelineState, start_time: float) -> ProjectRunResult:
    """Assemble ProjectRunResult from the final LangGraph state."""
    from app.agents.tracing import trace_store
    from app.core.supervisor import get_all_statuses

    run_id = state["run_id"]
    trace = await trace_store.get_trace(run_id)
    statuses = get_all_statuses()

    return ProjectRunResult(
        run_id=run_id,
        request=state.get("original_request", ""),
        requirements=state.get("requirements"),
        tech_plan=state.get("tech_plan"),
        code=state.get("code"),
        review=state.get("review"),
        test_result=state.get("test_result"),
        deployment_plan=state.get("deployment_plan"),
        marketing_copy=state.get("marketing_copy"),
        research_context=state.get("research_context"),
        negotiation_logs=state.get("negotiation_logs", []),
        trace=trace,
        agent_statuses={name: s.status for name, s in statuses.items()},
        success=not bool(state.get("fatal_error")),
        error=state.get("fatal_error"),
        duration_seconds=time.time() - start_time,
    )
