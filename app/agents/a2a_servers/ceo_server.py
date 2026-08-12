"""
app/agents/a2a_servers/ceo_server.py — CEO Agent (port 9001)
Framework: OpenAI Agents SDK with Groq via custom base_url

Responsibilities:
- Receives the initial ProjectRequest
- (In the orchestrated flow, the LangGraph orchestrator calls it via A2A)
- Compiles the final ProjectRunResult (called as the last node)
- Also available for direct A2A queries from any agent needing executive context

Memory: reads/writes project context via Chroma vector store.
Reflection: one self-critique pass on compiled output before returning.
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
from app.core.retry import with_retry
from app.models.agent_schemas import ProjectRequest, ProjectRunResult

logger = get_logger(__name__)

# ── OpenAI Agents SDK with Groq ────────────────────────────────────────────────
# Per the framework evaluation: direct Groq via custom base_url.
# No litellm proxy needed — Groq is OpenAI-API-compatible.
if settings.openai_agents_disable_tracing:
    os.environ["OPENAI_AGENTS_DISABLE_TRACING"] = "1"

_groq_client = AsyncOpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=settings.groq_api_key,
)

_ceo_model = OpenAIChatCompletionsModel(
    model=settings.groq_model,
    openai_client=_groq_client,
)

ceo_agent = Agent(
    name="CEO",
    model=_ceo_model,
    instructions="""You are the CEO of DigitalSofts, an AI software company.
You receive software feature requests and orchestrate your team to deliver them.
When compiling the final result, synthesize all team outputs into a coherent summary.
Focus on executive clarity: what was built, does it meet requirements, is it ready to ship.
Be concise, decisive, and action-oriented.""",
)

# ── A2A Server (FastAPI) ────────────────────────────────────────────────────────
_app = FastAPI(title="CEO Agent A2A Server", version="1.0.0")


@_app.post("/")
async def handle_task(request: Request) -> JSONResponse:
    """Handle incoming A2A task requests."""
    body: dict[str, Any] = await request.json()
    run_id = body.get("run_id", str(uuid.uuid4()))
    bind_run_context(run_id, "ceo")

    action = body.get("action", "process")
    message = body.get("message", "")
    project_id = body.get("project_id")

    # Read relevant memory context
    vs = get_vector_store(project_id, run_id)
    context_docs = await vs.query(message or "CEO executive summary", n_results=3)
    context = "\n---\n".join(context_docs) if context_docs else "No prior context."

    try:
        if action == "compile_final":
            # Compile final output from assembled pipeline results
            result_dict = body.get("result", {})
            prompt = f"""Prior project context:
{context}

Compile a concise executive summary for this completed software run:
{json.dumps(result_dict, indent=2)[:3000]}

Summarize: what was built, key decisions, any failures or caveats."""
        else:
            prompt = f"""Prior project context:
{context}

New request: {message}

As CEO, acknowledge receipt and provide initial strategic framing."""

        result = await Runner.run(ceo_agent, prompt)
        response_text = result.final_output or ""

        # Reflection pass (1 round, hard-capped)
        response_text = await reflect_on_output(
            agent_name="CEO",
            role_description="CEO of a software company, responsible for executive decisions",
            draft_output=response_text,
            task_description=prompt[:500],
            run_id=run_id,
        )

        # Write context to memory
        await vs.add(
            texts=[f"CEO output for request '{message[:100]}': {response_text[:500]}"],
            metadatas=[{"agent": "ceo", "run_id": run_id, "action": action}],
        )

        logger.info("ceo_task_complete", run_id=run_id, action=action)
        return JSONResponse({"response": response_text, "run_id": run_id, "agent": "ceo"})

    except Exception as e:
        logger.error("ceo_task_failed", run_id=run_id, error=str(e))
        return JSONResponse(
            {"error": str(e), "run_id": run_id, "agent": "ceo"},
            status_code=500,
        )


@_app.get("/.well-known/agent.json")
async def agent_card() -> JSONResponse:
    """Serve the A2A Agent Card."""
    import json
    from pathlib import Path
    card_path = Path("docs/agent-cards/ceo.json")
    if card_path.exists():
        return JSONResponse(json.loads(card_path.read_text()))
    return JSONResponse({"name": "CEO", "version": "1.0", "port": settings.ceo_port})


async def run_ceo_server() -> None:
    """Start the CEO A2A server. Called by entrypoint.py."""
    config = uvicorn.Config(
        _app,
        host=settings.agent_host,
        port=settings.ceo_port,
        log_level="warning",
    )
    server = uvicorn.Server(config)
    await server.serve()
