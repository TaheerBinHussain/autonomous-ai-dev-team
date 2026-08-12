"""
app/agents/a2a_servers/marketing_server.py — Marketing Agent (port 9008)
Framework: Agno

Responsibilities:
- Produces MarketingCopy: headline, tagline, feature bullets, CTA, target audience
- Lightweight, fast execution — Agno's strength for simpler self-contained roles

Memory: reads/writes project context via Agno's built-in storage + Chroma.
Reflection: one self-critique pass.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import uvicorn
from agno.agent import Agent as AgnoAgent
from agno.models.openai import OpenAIChat
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.agents.memory.vector_store import get_vector_store
from app.agents.reflection import reflect_on_output
from app.core.config import settings
from app.core.logging import bind_run_context, get_logger
from app.core.utils import parse_json_safely
from app.models.agent_schemas import MarketingCopy

logger = get_logger(__name__)

# Agno with Groq via OpenAI-compatible base_url
marketing_agent = AgnoAgent(
    model=OpenAIChat(
        id=settings.groq_model,
        base_url="https://api.groq.com/openai/v1",
        api_key=settings.groq_api_key,
    ),
    name="MarketingAgent",
    description="You are the marketing manager at DigitalSofts. You craft compelling user-facing copy for software features.",
    instructions=[
        "Write clear, benefit-focused marketing copy.",
        "Headline: memorable, 6-10 words.",
        "Tagline: one punchy sentence.",
        "Feature bullets: 3-5 concrete benefits (not features).",
        "CTA: action-oriented, one sentence.",
        "Respond with valid JSON only.",
    ],
    markdown=False,
)

_app = FastAPI(title="Marketing Agent A2A Server", version="1.0.0")


@_app.post("/")
async def handle_task(request: Request) -> JSONResponse:
    body: dict[str, Any] = await request.json()
    run_id = body.get("run_id", str(uuid.uuid4()))
    bind_run_context(run_id, "marketing")

    requirements_dict = body.get("requirements", {})
    project_id = body.get("project_id")

    vs = get_vector_store(project_id, run_id)
    context_docs = await vs.query("product marketing positioning", n_results=2)
    context = "\n---\n".join(context_docs) if context_docs else "No prior context."

    overview = requirements_dict.get("overview", "A new software feature")
    user_stories = requirements_dict.get("user_stories", [])
    audience_hint = user_stories[0].get("description", "") if user_stories else ""

    try:
        prompt = f"""Prior brand context:
{context[:300]}

Feature overview: {overview}
Target user hint: {audience_hint[:200]}

Produce MarketingCopy as valid JSON:
{{
  "headline": "...",
  "tagline": "...",
  "feature_bullets": ["...", "...", "..."],
  "cta": "...",
  "target_audience": "..."
}}"""

        response = marketing_agent.run(prompt)
        response_text = str(response.content if hasattr(response, "content") else response)

        response_text = await reflect_on_output(
            agent_name="Marketing",
            role_description="Marketing manager crafting compelling product copy",
            draft_output=str(response_text or ""),
            task_description=f"Create marketing copy for: {overview[:200]}",
            run_id=run_id,
        )

        mkt_dict = parse_json_safely(response_text)
        if isinstance(mkt_dict, dict) and ("headline" in mkt_dict or "tagline" in mkt_dict):
            marketing_copy = MarketingCopy(
                run_id=run_id,
                headline=mkt_dict.get("headline", ""),
                tagline=mkt_dict.get("tagline", ""),
                feature_bullets=mkt_dict.get("feature_bullets", []),
                cta=mkt_dict.get("cta", ""),
                target_audience=mkt_dict.get("target_audience", ""),
                raw=response_text,
            )
        else:
            marketing_copy = MarketingCopy(
                run_id=run_id,
                headline="Product Overview",
                tagline="",
                feature_bullets=[],
                cta="",
                raw=response_text,
            )

        await vs.add(
            texts=[f"Marketing copy: {marketing_copy.headline} — {marketing_copy.tagline}"],
            metadatas=[{"agent": "marketing", "run_id": run_id}],
        )

        logger.info("marketing_task_complete", run_id=run_id)
        return JSONResponse({"marketing_copy": marketing_copy.model_dump(), "run_id": run_id, "agent": "marketing"})

    except Exception as e:
        logger.error("marketing_task_failed", run_id=run_id, error=str(e))
        fallback = MarketingCopy(
            run_id=run_id,
            headline="New Feature",
            tagline=overview[:80],
            feature_bullets=["Improved productivity", "Better user experience"],
            raw=f"Error: {e}",
        )
        return JSONResponse({"marketing_copy": fallback.model_dump(), "run_id": run_id, "agent": "marketing"})


@_app.get("/.well-known/agent.json")
async def agent_card() -> JSONResponse:
    from pathlib import Path

    card_path = Path("docs/agent-cards/marketing.json")
    if card_path.exists():
        return JSONResponse(json.loads(card_path.read_text()))
    return JSONResponse({"name": "Marketing", "version": "1.0", "port": settings.marketing_port})


async def run_marketing_server() -> None:
    config = uvicorn.Config(
        _app,
        host=settings.agent_host,
        port=settings.marketing_port,
        log_level="warning",
    )
    server = uvicorn.Server(config)
    await server.serve()
