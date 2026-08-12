"""
app/models/agent_schemas.py — All Pydantic models used across the system.

Every payload exchanged between agents, the orchestrator, and the API
is typed here. This is the single source of truth for data shapes.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field


# ─── Infrastructure / v5 models ───────────────────────────────────────────────

class TraceEvent(BaseModel):
    """A single recorded hop in the agent pipeline.

    Written to TraceStore at the moment it happens (not reconstructed afterward).
    hop_type = "graph"       → LangGraph orchestrated this call
    hop_type = "direct_a2a"  → An agent called another agent directly (ad-hoc)
    """

    run_id: str
    source_agent: str
    target_agent: str
    framework: str  # e.g. "langgraph", "openai_agents", "crewai", "pydantic_ai", "agno"
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    hop_type: Literal["graph", "direct_a2a"]
    round_num: int | None = Field(
        default=None,
        description="Round number within a negotiation loop (Engineer↔Reviewer, Engineer↔QA)",
    )
    success: bool = True
    payload_summary: str = Field(
        default="",
        description="Short human-readable summary of what was sent/returned",
    )
    error: str | None = None


class AgentStatus(BaseModel):
    """Runtime status of a single A2A agent server, maintained by supervisor.py."""

    name: str
    status: Literal["up", "down"]
    restart_count: int = 0
    last_error: str | None = None


# ─── Pipeline payload models ───────────────────────────────────────────────────

class ProjectRequest(BaseModel):
    """Initial request from the user, received by the CEO agent."""

    request: str = Field(..., description="Natural language description of the feature to build")
    run_id: str = Field(..., description="Unique ID for this pipeline run (UUID)")
    project_id: str | None = Field(
        default=None,
        description="Optional project identifier for memory scoping across runs",
    )


class UserStory(BaseModel):
    """A single user story / acceptance criterion."""

    title: str
    description: str
    acceptance_criteria: list[str] = Field(default_factory=list)


class Requirements(BaseModel):
    """Output of the Product Manager agent."""

    run_id: str
    overview: str
    user_stories: list[UserStory]
    out_of_scope: list[str] = Field(default_factory=list)
    raw: str = Field(default="", description="Full text output for context")


class ArchitectureDecision(BaseModel):
    """A single architecture decision record."""

    topic: str
    decision: str
    rationale: str


class TechPlan(BaseModel):
    """Output of the CTO agent."""

    run_id: str
    summary: str
    tech_stack: list[str]
    architecture_decisions: list[ArchitectureDecision] = Field(default_factory=list)
    implementation_steps: list[str]
    risks: list[str] = Field(default_factory=list)
    diagram_mermaid: str | None = Field(default=None, description="Mermaid.js diagram string for visualization")
    raw: str = Field(default="")


class CodeFile(BaseModel):
    """A single generated source file."""

    path: str = Field(..., description="Relative file path, e.g. 'src/api/routes.py'")
    content: str
    language: str = Field(default="python")


class CodeArtifact(BaseModel):
    """Output of the Engineer agent."""

    run_id: str
    files: list[CodeFile]
    summary: str
    dependencies: list[str] = Field(default_factory=list)
    notes: str = Field(default="")
    revision: int = Field(
        default=1,
        description="Revision number — increments on each negotiate/revise round",
    )


class ReviewIssue(BaseModel):
    """A single code review finding."""

    severity: Literal["critical", "major", "minor", "suggestion"]
    file_path: str | None = None
    line_hint: str | None = None
    description: str
    suggested_fix: str | None = None


class ReviewResult(BaseModel):
    """Output of the Reviewer agent."""

    run_id: str
    approved: bool = Field(..., description="True if code is approved to proceed to QA")
    issues: list[ReviewIssue] = Field(default_factory=list)
    summary: str
    round_num: int = Field(
        default=1,
        description="Which negotiation round this review belongs to (1-3)",
    )


class TestCase(BaseModel):
    """A single test case produced by QA."""

    name: str
    code: str
    expected_outcome: str


class TestResult(BaseModel):
    """Output of the QA agent — structured pass/fail, validated by Pydantic AI."""

    run_id: str
    passed: bool
    test_cases: list[TestCase] = Field(default_factory=list)
    passed_count: int = 0
    failed_count: int = 0
    error_output: str | None = None
    summary: str
    round_num: int = Field(default=1)


class DeploymentStep(BaseModel):
    """A single step in the deployment plan."""

    order: int
    description: str
    command: str | None = None
    notes: str | None = None


class DeploymentPlan(BaseModel):
    """Output of the DevOps agent — structured and validated by Pydantic AI."""

    run_id: str
    platform: str = Field(default="render.com free tier")
    environment_variables: dict[str, str] = Field(default_factory=dict)
    steps: list[DeploymentStep]
    health_check_url: str | None = None
    rollback_steps: list[str] = Field(default_factory=list)
    notes: str = Field(default="")


class MarketingCopy(BaseModel):
    """Output of the Marketing agent."""

    run_id: str
    headline: str
    tagline: str
    feature_bullets: list[str]
    cta: str = Field(default="", description="Call to action")
    target_audience: str = Field(default="")
    raw: str = Field(default="")


class ResearchAnswer(BaseModel):
    """Output of the Research agent."""

    run_id: str
    question: str
    answer: str
    sources: list[str] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "medium"


class NegotiationRecord(BaseModel):
    """Record of a single Engineer↔Reviewer or Engineer↔QA negotiation loop."""

    loop_type: Literal["engineer_reviewer", "engineer_qa"]
    rounds_completed: int
    capped: bool = Field(default=False, description="True if the 3-round cap was hit")
    final_approved: bool


class ProjectRunResult(BaseModel):
    """Final output returned by POST /projects/run and compiled by the CEO agent."""

    run_id: str
    request: str
    requirements: Requirements | None = None
    tech_plan: TechPlan | None = None
    code: CodeArtifact | None = None
    review: ReviewResult | None = None
    test_result: TestResult | None = None
    deployment_plan: DeploymentPlan | None = None
    marketing_copy: MarketingCopy | None = None
    research_context: ResearchAnswer | None = None
    negotiation_logs: list[NegotiationRecord] = Field(default_factory=list)

    # v5: full trace of every hop from TraceStore
    trace: list[TraceEvent] = Field(
        default_factory=list,
        description="Every hop that occurred during this run, tagged graph vs direct_a2a",
    )

    # v5: per-agent status at time of run completion
    agent_statuses: dict[str, str] = Field(
        default_factory=dict,
        description="Map of agent_name → 'up'/'down' at time of result compilation",
    )

    # Outcome
    success: bool = True
    error: str | None = None
    duration_seconds: float | None = None
