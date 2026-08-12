"""
app/agents/a2a_servers/research_server.py — Research Agent (port 9009)
Framework: Agno

Responsibilities:
- Answers factual/technical questions sent by ANY other agent via direct A2A
- Supports CTO's plan, Engineer's implementation, etc.
- Agno's built-in knowledge retrieval makes this natural
- Also called by the LangGraph orchestrator as a scripted pipeline step

Memory: reads/writes project context — especially useful for caching research results.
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
from app.models.agent_schemas import ResearchAnswer

logger = get_logger(__name__)

# Agno with Groq
research_agent = AgnoAgent(
    model=OpenAIChat(
        id=settings.groq_model,
        base_url="https://api.groq.com/openai/v1",
        api_key=settings.groq_api_key,
    ),
    name="ResearchAgent",
    description="You are the technical research specialist at DigitalSofts. You answer technical and factual questions to support other agents.",
    instructions=[
        "Provide accurate, actionable technical answers.",
        "Cite confidence level: high, medium, or low.",
        "Include specific library names, version constraints, or patterns where relevant.",
        "Be concise — other agents are waiting on your answer.",
        "Respond with valid JSON only.",
    ],
    markdown=False,
)

_app = FastAPI(title="Research Agent A2A Server", version="1.0.0")


@_app.post("/")
async def handle_task(request: Request) -> JSONResponse:
    body: dict[str, Any] = await request.json()
    run_id = body.get("run_id", str(uuid.uuid4()))
    bind_run_context(run_id, "research")

    question = body.get("question", "")
    project_id = body.get("project_id")

    vs = get_vector_store(project_id, run_id)

    # Check memory first — we may have already researched this
    cached_docs = await vs.query(question, n_results=3)
    cached_context = "\n---\n".join(cached_docs) if cached_docs else ""

    try:
        prompt = f"""Cached research context:
{cached_context[:500] if cached_context else "None."}

Question from another agent:
{question}

Respond with valid JSON:
{{
  "answer": "...",
  "sources": ["library X v1.2", "pattern Y", ...],
  "confidence": "high|medium|low"
}}"""

        response = research_agent.run(prompt)
        response_text = str(response.content if hasattr(response, "content") else response)

        response_text = await reflect_on_output(
            agent_name="Research",
            role_description="Technical researcher providing accurate answers to engineering questions",
            draft_output=str(response_text or ""),
            task_description=question[:300],
            run_id=run_id,
        )

        res_dict = parse_json_safely(response_text)
        if isinstance(res_dict, dict) and "answer" in res_dict:
            research_answer = ResearchAnswer(
                run_id=run_id,
                question=question,
                answer=res_dict.get("answer", ""),
                sources=res_dict.get("sources", []),
                confidence=res_dict.get("confidence", "medium"),
            )
        else:
            research_answer = ResearchAnswer(
                run_id=run_id,
                question=question,
                answer=response_text,
                confidence="low",
            )

        # Cache the research result
        await vs.add(
            texts=[f"Research Q: {question[:100]}\nA: {research_answer.answer[:300]}"],
            metadatas=[{"agent": "research", "run_id": run_id, "confidence": research_answer.confidence}],
        )

        logger.info(
            "research_task_complete",
            run_id=run_id,
            question=question[:80],
            confidence=research_answer.confidence,
        )
        return JSONResponse({"research_answer": research_answer.model_dump(), "run_id": run_id, "agent": "research"})

    except Exception as e:
        logger.error("research_task_failed", run_id=run_id, error=str(e))
        fallback = ResearchAnswer(
            run_id=run_id,
            question=question,
            answer=f"Research agent error: {str(e)[:100]}. Please proceed with best judgment.",
            confidence="low",
        )
        return JSONResponse({"research_answer": fallback.model_dump(), "run_id": run_id, "agent": "research"})


@_app.get("/.well-known/agent.json")
async def agent_card() -> JSONResponse:
    from pathlib import Path

    card_path = Path("docs/agent-cards/research.json")
    if card_path.exists():
        return JSONResponse(json.loads(card_path.read_text()))
    return JSONResponse({"name": "Research", "version": "1.0", "port": settings.research_port})


async def run_research_server() -> None:
    config = uvicorn.Config(
        _app,
        host=settings.agent_host,
        port=settings.research_port,
        log_level="warning",
    )
    server = uvicorn.Server(config)
    await server.serve()
