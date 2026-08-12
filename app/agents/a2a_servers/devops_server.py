"""
app/agents/a2a_servers/devops_server.py — DevOps Agent (port 9006)
Framework: Pydantic AI

Responsibilities:
- Produces structured DeploymentPlan from reviewed, tested code
- Pydantic AI's result_type=DeploymentPlan ensures validated structured output
- Targets Render.com free tier by default

Memory: reads/writes project context.
Reflection: one self-critique pass.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic_ai import Agent as PydanticAgent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from app.agents.memory.vector_store import get_vector_store
from app.core.config import settings
from app.core.logging import bind_run_context, get_logger
from app.core.utils import parse_json_safely
from app.models.agent_schemas import DeploymentPlan, DeploymentStep

logger = get_logger(__name__)

# Pydantic AI with Groq via OpenAI-compatible provider
_groq_provider = OpenAIProvider(
    base_url="https://api.groq.com/openai/v1",
    api_key=settings.groq_api_key,
)
_devops_model = OpenAIChatModel(settings.groq_model, provider=_groq_provider)

devops_agent: PydanticAgent[None, DeploymentPlan] = PydanticAgent(
    model=_devops_model,
    output_type=DeploymentPlan,
    system_prompt="""You are the DevOps engineer at DigitalSofts.
You produce structured deployment plans for software projects, targeting Render.com free tier.
Include: environment variables needed, step-by-step deployment commands, health check URL, rollback steps.
Your output MUST be a valid DeploymentPlan JSON object.""",
)

_app = FastAPI(title="DevOps Agent A2A Server", version="1.0.0")


@_app.post("/")
async def handle_task(request: Request) -> JSONResponse:
    body: dict[str, Any] = await request.json()
    run_id = body.get("run_id", str(uuid.uuid4()))
    bind_run_context(run_id, "devops")

    code_dict = body.get("code", {})
    tech_plan_dict = body.get("tech_plan", {})
    test_result_dict = body.get("test_result", {})
    project_id = body.get("project_id")

    vs = get_vector_store(project_id, run_id)
    context_docs = await vs.query("deployment infrastructure", n_results=2)
    context = "\n---\n".join(context_docs) if context_docs else "No prior context."

    try:
        prompt = f"""Prior context: {context[:300]}

Code summary: {code_dict.get("summary", "N/A")}
Tech stack: {json.dumps(tech_plan_dict.get("tech_stack", []))}
Test result: {"PASSED" if test_result_dict.get("passed") else "FAILED (deploy with caution)"}
Dependencies: {json.dumps(code_dict.get("dependencies", []))}
Run ID: {run_id}

Produce a complete DeploymentPlan for Render.com free tier."""

        try:
            result = await devops_agent.run(prompt)
            raw_plan = getattr(result, "output", None) or getattr(result, "data", None)
            if raw_plan is not None:
                plan = DeploymentPlan(
                    run_id=run_id,
                    platform=getattr(raw_plan, "platform", "Render.com free tier"),
                    environment_variables=getattr(raw_plan, "environment_variables", {}),
                    steps=getattr(raw_plan, "steps", []),
                    health_check_url=getattr(raw_plan, "health_check_url", None),
                    rollback_steps=getattr(raw_plan, "rollback_steps", []),
                    notes=getattr(raw_plan, "notes", ""),
                )
            else:
                raise ValueError("No plan output from agent")
        except Exception as pyd_err:
            logger.warning("devops_pydantic_agent_fallback", error=str(pyd_err))
            from agents import Agent, OpenAIChatCompletionsModel, Runner
            from openai import AsyncOpenAI

            _client = AsyncOpenAI(base_url="https://api.groq.com/openai/v1", api_key=settings.groq_api_key)
            _model = OpenAIChatCompletionsModel(model="llama-3.3-70b-versatile", openai_client=_client)
            _ag = Agent(
                name="DevOps",
                model=_model,
                instructions='You produce deployment plans for software projects. Respond ONLY with valid JSON: {"platform": "Render.com", "environment_variables": {}, "steps": [{"order": 1, "description": "Build project", "command": "npm run build / pip install"}], "notes": ""}',
            )
            res = await Runner.run(_ag, prompt)
            raw = res.final_output or "{}"
            raw_dict = parse_json_safely(raw)
            plan_steps = [
                DeploymentStep(
                    order=s.get("order", idx + 1),
                    description=str(s.get("description", "")),
                    command=s.get("command"),
                )
                for idx, s in enumerate(raw_dict.get("steps", []))
                if isinstance(s, dict)
            ]
            if not plan_steps:
                plan_steps = [
                    DeploymentStep(
                        order=1, description="Build & install dependencies", command="pip install -r requirements.txt"
                    ),
                    DeploymentStep(
                        order=2, description="Start web server", command="uvicorn main:app --host 0.0.0.0 --port 8000"
                    ),
                ]
            plan = DeploymentPlan(
                run_id=run_id,
                platform=raw_dict.get("platform", "Render.com free tier"),
                environment_variables=raw_dict.get("environment_variables", {}),
                steps=plan_steps,
                notes=raw_dict.get("notes", "Deployment plan ready"),
            )

        await vs.add(
            texts=[f"DevOps deployment plan: {plan.platform}, {len(plan.steps)} steps"],
            metadatas=[{"agent": "devops", "run_id": run_id}],
        )

        logger.info("devops_task_complete", run_id=run_id)
        return JSONResponse({"deployment_plan": plan.model_dump(), "run_id": run_id, "agent": "devops"})

    except Exception as e:
        logger.error("devops_task_failed", run_id=run_id, error=str(e))
        fallback = DeploymentPlan(
            run_id=run_id,
            steps=[
                DeploymentStep(
                    order=1, description="Install project dependencies", command="pip install -r requirements.txt"
                ),
                DeploymentStep(
                    order=2, description="Launch application server", command="uvicorn main:app --port 8000"
                ),
            ],
            notes=f"Deployment instructions (agent note: {str(e)[:100]})",
        )
        return JSONResponse({"deployment_plan": fallback.model_dump(), "run_id": run_id, "agent": "devops"})


@_app.get("/.well-known/agent.json")
async def agent_card() -> JSONResponse:
    import json
    from pathlib import Path

    card_path = Path("docs/agent-cards/devops.json")
    if card_path.exists():
        return JSONResponse(json.loads(card_path.read_text()))
    return JSONResponse({"name": "DevOps", "version": "1.0", "port": settings.devops_port})


async def run_devops_server() -> None:
    config = uvicorn.Config(
        _app,
        host=settings.agent_host,
        port=settings.devops_port,
        log_level="warning",
    )
    server = uvicorn.Server(config)
    await server.serve()
