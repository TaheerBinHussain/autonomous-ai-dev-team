"""
app/agents/a2a_servers/cto_server.py — CTO Agent (port 9002)
Framework: OpenAI Agents SDK with Groq via custom base_url

Responsibilities:
- Receives ProjectRequest + Requirements (from PM)
- Produces TechPlan with tech stack, architecture decisions, implementation steps
- May call Research agent directly (direct A2A) for factual technical lookups

Memory: reads/writes project context.
Reflection: one self-critique pass.
"""
from __future__ import annotations

import json
import os
import uuid
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from openai import AsyncOpenAI
from agents import Agent, OpenAIChatCompletionsModel, Runner

from app.agents.memory.vector_store import get_vector_store
from app.core.config import settings
from app.core.logging import get_logger, bind_run_context
from app.core.utils import parse_json_safely
from app.models.agent_schemas import (
    ArchitectureDecision,
    TechPlan,
)

logger = get_logger(__name__)

if settings.openai_agents_disable_tracing:
    os.environ["OPENAI_AGENTS_DISABLE_TRACING"] = "1"

_groq_client = AsyncOpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=settings.groq_api_key,
)

_cto_model = OpenAIChatCompletionsModel(
    model=settings.groq_model,
    openai_client=_groq_client,
)

cto_agent = Agent(
    name="CTO",
    model=_cto_model,
    instructions="""You are the CTO of DigitalSofts, a software company.
You receive feature requests and produce detailed technical plans.
Your output must include: technology stack choices with rationale, architecture decisions,
step-by-step implementation plan, and risk assessment.
Format your tech plan as structured JSON matching the TechPlan schema.""",
)

_app = FastAPI(title="CTO Agent A2A Server", version="1.0.0")


@_app.post("/")
async def handle_task(request: Request) -> JSONResponse:
    body: dict[str, Any] = await request.json()
    run_id = body.get("run_id", str(uuid.uuid4()))
    bind_run_context(run_id, "cto")

    message = body.get("message", "")
    project_id = body.get("project_id")

    vs = get_vector_store(project_id, run_id)
    context_docs = await vs.query(message or "technical architecture", n_results=3)
    context = "\n---\n".join(context_docs) if context_docs else "No prior context."

    try:
        prompt = f"""You are the CTO of DigitalSofts. Produce a detailed TechPlan for this feature request.

Feature request: {message}

Respond ONLY with valid JSON matching this exact schema (no markdown, no explanation):
{{
  "summary": "one-paragraph summary",
  "tech_stack": ["technology1", "technology2"],
  "architecture_decisions": [{{"topic": "...", "decision": "...", "rationale": "..."}}],
  "implementation_steps": ["step1", "step2"],
  "risks": ["risk1"]
}}"""

        result = await Runner.run(cto_agent, prompt)
        response_text = result.final_output or "{}"

        # Parse into TechPlan
        plan_dict = parse_json_safely(response_text)
        if isinstance(plan_dict, dict) and "summary" in plan_dict:
            tech_plan = TechPlan(
                run_id=run_id,
                summary=plan_dict.get("summary", ""),
                tech_stack=plan_dict.get("tech_stack", []),
                architecture_decisions=[
                    ArchitectureDecision(**d)
                    for d in plan_dict.get("architecture_decisions", [])
                    if isinstance(d, dict)
                ],
                implementation_steps=plan_dict.get("implementation_steps", []),
                risks=plan_dict.get("risks", []),
                raw=response_text,
            )
        else:
            tech_plan = TechPlan(
                run_id=run_id,
                summary=response_text[:500],
                tech_stack=[],
                implementation_steps=[],
                raw=response_text,
            )

        await vs.add(
            texts=[f"CTO TechPlan: {tech_plan.summary}"],
            metadatas=[{"agent": "cto", "run_id": run_id}],
        )

        logger.info("cto_task_complete", run_id=run_id)
        return JSONResponse({"tech_plan": tech_plan.model_dump(), "run_id": run_id, "agent": "cto"})

    except Exception as e:
        logger.error("cto_task_failed", run_id=run_id, error=str(e))
        return JSONResponse({"error": str(e), "run_id": run_id, "agent": "cto"}, status_code=500)


@_app.get("/.well-known/agent.json")
async def agent_card() -> JSONResponse:
    import json
    from pathlib import Path
    card_path = Path("docs/agent-cards/cto.json")
    if card_path.exists():
        return JSONResponse(json.loads(card_path.read_text()))
    return JSONResponse({"name": "CTO", "version": "1.0", "port": settings.cto_port})


async def run_cto_server() -> None:
    config = uvicorn.Config(
        _app,
        host=settings.agent_host,
        port=settings.cto_port,
        log_level="warning",
    )
    server = uvicorn.Server(config)
    await server.serve()
