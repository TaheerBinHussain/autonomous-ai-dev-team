"""
app/agents/a2a_servers/product_manager_server.py — Product Manager Agent (port 9003)
Framework: OpenAI Agents SDK with Groq

Responsibilities:
- Receives feature request
- Produces structured Requirements: user stories, acceptance criteria, out-of-scope items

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
from app.agents.reflection import reflect_on_output
from app.core.config import settings
from app.core.logging import get_logger, bind_run_context
from app.core.utils import parse_json_safely
from app.models.agent_schemas import Requirements, UserStory

logger = get_logger(__name__)

if settings.openai_agents_disable_tracing:
    os.environ["OPENAI_AGENTS_DISABLE_TRACING"] = "1"

_groq_client = AsyncOpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=settings.groq_api_key,
)

_pm_model = OpenAIChatCompletionsModel(
    model=settings.groq_model,
    openai_client=_groq_client,
)

pm_agent = Agent(
    name="ProductManager",
    model=_pm_model,
    instructions="""You are the Product Manager at DigitalSofts.
You translate business feature requests into clear, actionable requirements.
Your output must include: an overview, user stories with acceptance criteria, and out-of-scope clarifications.
Be precise about what is and is not included. Write from the user's perspective.
Format your requirements as structured JSON matching the Requirements schema.""",
)

_app = FastAPI(title="Product Manager A2A Server", version="1.0.0")


@_app.post("/")
async def handle_task(request: Request) -> JSONResponse:
    body: dict[str, Any] = await request.json()
    run_id = body.get("run_id", str(uuid.uuid4()))
    bind_run_context(run_id, "product_manager")

    message = body.get("message", "")
    project_id = body.get("project_id")

    vs = get_vector_store(project_id, run_id)
    context_docs = await vs.query(message or "product requirements", n_results=3)
    context = "\n---\n".join(context_docs) if context_docs else "No prior context."
    try:
        prompt = f"""You are a Product Manager. Produce requirements for this feature request.

Feature request: {message}

Respond ONLY with valid JSON (no markdown, no explanation):
{{
  "overview": "brief overview of the feature",
  "user_stories": [
    {{
      "title": "As a user, I want ...",
      "description": "detailed description",
      "acceptance_criteria": ["criterion 1", "criterion 2"]
    }}
  ],
  "out_of_scope": ["item not included 1"]
}}"""

        result = await Runner.run(pm_agent, prompt)
        response_text = result.final_output or "{}"

        def _clean_str(item: Any) -> str:
            if isinstance(item, str):
                return item
            if isinstance(item, dict):
                return str(item.get("description") or item.get("text") or (list(item.values())[0] if item else ""))
            return str(item)

        req_dict = parse_json_safely(response_text)
        if isinstance(req_dict, dict) and ("overview" in req_dict or "user_stories" in req_dict):
            requirements = Requirements(
                run_id=run_id,
                overview=req_dict.get("overview", ""),
                user_stories=[
                    UserStory(
                        title=str(s.get("title", "")),
                        description=str(s.get("description", "")),
                        acceptance_criteria=[
                            _clean_str(c) for c in s.get("acceptance_criteria", []) if c
                        ],
                    )
                    for s in req_dict.get("user_stories", [])
                    if isinstance(s, dict)
                ],
                out_of_scope=[
                    _clean_str(o) for o in req_dict.get("out_of_scope", []) if o
                ],
                raw=response_text,
            )
        else:
            requirements = Requirements(
                run_id=run_id,
                overview=response_text[:500],
                user_stories=[],
                raw=response_text,
            )

        await vs.add(
            texts=[f"Requirements overview: {requirements.overview}"],
            metadatas=[{"agent": "product_manager", "run_id": run_id}],
        )

        logger.info("pm_task_complete", run_id=run_id)
        return JSONResponse({"requirements": requirements.model_dump(), "run_id": run_id, "agent": "product_manager"})

    except Exception as e:
        logger.error("pm_task_failed", run_id=run_id, error=str(e))
        return JSONResponse({"error": str(e), "run_id": run_id, "agent": "product_manager"}, status_code=500)


@_app.get("/.well-known/agent.json")
async def agent_card() -> JSONResponse:
    import json
    from pathlib import Path
    card_path = Path("docs/agent-cards/product_manager.json")
    if card_path.exists():
        return JSONResponse(json.loads(card_path.read_text()))
    return JSONResponse({"name": "ProductManager", "version": "1.0", "port": settings.pm_port})


async def run_pm_server() -> None:
    config = uvicorn.Config(
        _app,
        host=settings.agent_host,
        port=settings.pm_port,
        log_level="warning",
    )
    server = uvicorn.Server(config)
    await server.serve()
