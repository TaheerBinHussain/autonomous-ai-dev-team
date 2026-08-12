"""
app/agents/a2a_servers/reviewer_server.py — Reviewer Agent (port 9005)
Framework: CrewAI

Responsibilities:
- Reviews CodeArtifact from Engineer
- Returns ReviewResult: approved flag + list of ReviewIssues
- Part of the 3-round-capped Engineer↔Reviewer negotiation loop

Memory: reads/writes project context.
Reflection: one self-critique pass.
"""
from __future__ import annotations

import json
import uuid
from typing import Any

import uvicorn
import crewai.llms.cache
from crewai import Agent as CrewAgent, Crew, Task
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.agents.memory.vector_store import get_vector_store
from app.agents.reflection import reflect_on_output
from app.core.config import settings
from app.core.logging import get_logger, bind_run_context
from app.core.retry import with_retry
from app.core.utils import parse_json_safely
from app.models.agent_schemas import ReviewIssue, ReviewResult

logger = get_logger(__name__)

# Prevent Groq 400 Bad Request error from crewai cache_breakpoint attribute
crewai.llms.cache.mark_cache_breakpoint = lambda message: message

# CrewAI uses LiteLLM under the hood — pass model as a string
_llm = f"groq/{settings.groq_model}"

reviewer_agent = CrewAgent(
    role="Code Reviewer",
    goal="Review code thoroughly and identify issues that would prevent production readiness",
    backstory="Senior engineer who reviews code for correctness, security, maintainability, and test coverage.",
    llm=_llm,
    verbose=False,
)

_app = FastAPI(title="Reviewer Agent A2A Server", version="1.0.0")


@_app.post("/")
async def handle_task(request: Request) -> JSONResponse:
    body: dict[str, Any] = await request.json()
    run_id = body.get("run_id", str(uuid.uuid4()))
    bind_run_context(run_id, "reviewer")

    code_dict = body.get("code", {})
    round_num = body.get("round_num", 1)
    project_id = body.get("project_id")

    vs = get_vector_store(project_id, run_id)
    context_docs = await vs.query("code review", n_results=2)
    context = "\n---\n".join(context_docs) if context_docs else ""

    # Build file summary for review
    files_summary = "\n".join(
        f"=== {f.get('path', '?')} ===\n{f.get('content', '')[:800]}"
        for f in code_dict.get("files", [])[:5]
    )

    try:
        task = Task(
            description=f"""Review the following code (round {round_num} of 3).

Prior context: {context[:300]}

Code to review:
{files_summary[:3000]}

Summary: {code_dict.get('summary', '')}

Respond with JSON:
{{
  "approved": true/false,
  "issues": [
    {{"severity": "critical|major|minor|suggestion", "file_path": "...", "description": "...", "suggested_fix": "..."}}
  ],
  "summary": "overall assessment"
}}

Approve ONLY if there are no critical or major issues.""",
            expected_output="JSON review result",
            agent=reviewer_agent,
        )
        crew = Crew(agents=[reviewer_agent], tasks=[task], verbose=False)
        try:
            crew_output = await crew.kickoff_async()
        except Exception as llm_err:
            logger.warning("reviewer_llm_rate_limit_fallback", error=str(llm_err))
            reviewer_agent.llm = "groq/qwen3.6-27b"
            crew = Crew(agents=[reviewer_agent], tasks=[task], verbose=False)
            crew_output = await crew.kickoff_async()
            reviewer_agent.llm = _llm  # Reset
        response_text = str(crew_output)

        response_text = await reflect_on_output(
            agent_name="Reviewer",
            role_description="Code reviewer ensuring production-quality code",
            draft_output=response_text,
            task_description=f"Review code for correctness and quality (round {round_num})",
            run_id=run_id,
        )

        rev_dict = parse_json_safely(response_text)
        if isinstance(rev_dict, dict) and ("approved" in rev_dict or "issues" in rev_dict):
            review = ReviewResult(
                run_id=run_id,
                approved=rev_dict.get("approved", False),
                issues=[
                    ReviewIssue(
                        severity=i.get("severity", "minor"),
                        file_path=i.get("file_path"),
                        description=i.get("description", ""),
                        suggested_fix=i.get("suggested_fix"),
                    )
                    for i in rev_dict.get("issues", [])
                ],
                summary=rev_dict.get("summary", ""),
                round_num=round_num,
            )
        else:
            review = ReviewResult(
                run_id=run_id,
                approved=False,
                issues=[ReviewIssue(severity="major", description=response_text[:300])],
                summary="Review parsing failed",
                round_num=round_num,
            )

        await vs.add(
            texts=[f"Review round {round_num}: {review.summary}"],
            metadatas=[{"agent": "reviewer", "run_id": run_id, "round": round_num, "approved": review.approved}],
        )

        logger.info("reviewer_task_complete", run_id=run_id, approved=review.approved, round=round_num)
        return JSONResponse({"review": review.model_dump(), "run_id": run_id, "agent": "reviewer"})

    except Exception as e:
        logger.error("reviewer_task_failed", run_id=run_id, error=str(e))
        return JSONResponse({"error": str(e), "run_id": run_id, "agent": "reviewer"}, status_code=500)


@_app.get("/.well-known/agent.json")
async def agent_card() -> JSONResponse:
    import json
    from pathlib import Path
    card_path = Path("docs/agent-cards/reviewer.json")
    if card_path.exists():
        return JSONResponse(json.loads(card_path.read_text()))
    return JSONResponse({"name": "Reviewer", "version": "1.0", "port": settings.reviewer_port})


async def run_reviewer_server() -> None:
    config = uvicorn.Config(
        _app,
        host=settings.agent_host,
        port=settings.reviewer_port,
        log_level="warning",
    )
    server = uvicorn.Server(config)
    await server.serve()
