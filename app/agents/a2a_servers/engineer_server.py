"""
app/agents/a2a_servers/engineer_server.py — Engineer Agent (port 9004)
Framework: CrewAI

Responsibilities:
- Writes code (CodeArtifact) based on Requirements + TechPlan
- Accepts revision requests from Reviewer (action='revise')
- Accepts fix requests from QA (action='fix_tests')
- May query Research directly (direct A2A) for factual lookups mid-implementation

Memory: reads/writes project context.
Reflection: one self-critique pass.
Never eval() or exec() LLM output — code runs only via subprocess in QA.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import crewai.llms.cache
import uvicorn
from crewai import Agent as CrewAgent
from crewai import Crew, Task
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.agents.memory.vector_store import get_vector_store
from app.agents.reflection import reflect_on_output
from app.core.config import settings
from app.core.logging import bind_run_context, get_logger
from app.core.retry import with_retry
from app.core.utils import parse_json_safely
from app.models.agent_schemas import CodeArtifact, CodeFile

logger = get_logger(__name__)

# Prevent Groq 400 Bad Request error from crewai cache_breakpoint attribute
crewai.llms.cache.mark_cache_breakpoint = lambda message: message

# CrewAI uses LiteLLM under the hood — pass model as a string
_llm = f"groq/{settings.groq_model}"

engineer_agent = CrewAgent(
    role="Software Engineer",
    goal="Write clean, working, well-tested code based on requirements and technical plan",
    backstory="Expert software engineer who writes production-quality code with clear structure.",
    llm=_llm,
    verbose=False,
)

_app = FastAPI(title="Engineer Agent A2A Server", version="1.0.0")


@with_retry
async def _generate_code(
    requirements: dict[str, Any],
    tech_plan: dict[str, Any],
    run_id: str,
    project_id: str | None,
    context: str,
    original_request: str = "",
    review_feedback: str = "",
    test_failures: str = "",
    existing_code: dict[str, Any] | None = None,
    action: str = "implement",
    revision: int = 1,
) -> CodeArtifact:
    """Use CrewAI to generate or revise code."""

    code_str = json.dumps(existing_code.get("files", []) if isinstance(existing_code, dict) else [], indent=2)[:2000]

    rules = """RULES:
- If the USER REQUEST mentions website, web app, html, css, UI, or portfolio/frontend, produce web files (index.html, styles.css, script.js).
- If the request specifies Python or backend, produce Python files."""

    if action == "revise":
        task_description = f"""You are a Software Engineer. Revise the code based on reviewer feedback.

USER REQUEST: {original_request}

{rules}

Existing Code Files:
{code_str}

Reviewer feedback:
{review_feedback}

Requirements: {json.dumps(requirements, indent=2)[:1000]}
Tech plan: {json.dumps(tech_plan, indent=2)[:500]}

Produce the revised implementation as JSON:
{{"files": [{{"path": "index.html", "content": "revised html here", "language": "html"}}], "summary": "...", "dependencies": [], "notes": ""}}

IMPORTANT: Respond ONLY with valid JSON, no markdown, no explanation."""
    elif action == "fix_tests":
        task_description = f"""You are a Software Engineer. Fix the code to pass the failing tests.

USER REQUEST: {original_request}

{rules}

Existing Code Files:
{code_str}

Test failures:
{test_failures}

Requirements: {json.dumps(requirements, indent=2)[:1000]}

Produce fixed code as JSON:
{{"files": [{{"path": "index.html", "content": "fixed code here", "language": "html"}}], "summary": "...", "dependencies": [], "notes": ""}}

IMPORTANT: Respond ONLY with valid JSON, no markdown, no explanation."""
    else:
        task_description = f"""You are a Software Engineer. Implement the following user request.

USER REQUEST: {original_request}

Requirements:
{json.dumps(requirements, indent=2)[:1500]}

Tech plan:
{json.dumps(tech_plan, indent=2)[:1000]}

{rules}

Produce the complete implementation as JSON:
{{"files": [{{"path": "index.html", "content": "full html code here", "language": "html"}}], "summary": "one-line summary", "dependencies": [], "notes": ""}}

IMPORTANT: Respond ONLY with valid JSON. No markdown fences, no explanation, no preamble. The files array must contain real, working code files that fulfill the USER REQUEST above."""

    task = Task(
        description=task_description,
        expected_output="Valid JSON with code files",
        agent=engineer_agent,
    )
    crew = Crew(agents=[engineer_agent], tasks=[task], verbose=False)
    try:
        crew_output = await crew.kickoff_async()
    except Exception as llm_err:
        logger.warning("engineer_llm_rate_limit_fallback", error=str(llm_err))
        # Fallback to secondary Groq model if primary is rate-limited
        engineer_agent.llm = "groq/llama3-70b-8192"
        crew = Crew(agents=[engineer_agent], tasks=[task], verbose=False)
        crew_output = await crew.kickoff_async()
        engineer_agent.llm = _llm  # Reset
    response_text = str(crew_output)

    # Reflection
    response_text = await reflect_on_output(
        agent_name="Engineer",
        role_description="Software engineer who writes clean, working code",
        draft_output=response_text,
        task_description=task_description[:500],
        run_id=run_id,
    )

    code_dict = parse_json_safely(response_text)
    if isinstance(code_dict, dict) and "files" in code_dict:
        parsed_files = []
        for f in code_dict.get("files", []):
            if isinstance(f, dict):
                p = str(f.get("path") or f.get("name") or f.get("filename") or "index.html")
                c = str(f.get("content") or "")
                l = str(
                    f.get("language")
                    or f.get("lang")
                    or (
                        "html"
                        if p.endswith(".html")
                        else "css"
                        if p.endswith(".css")
                        else "javascript"
                        if p.endswith(".js")
                        else "python"
                    )
                )
                parsed_files.append(CodeFile(path=p, content=c, language=l))
        if parsed_files:
            return CodeArtifact(
                run_id=run_id,
                files=parsed_files,
                summary=str(code_dict.get("summary") or "Code implementation completed"),
                dependencies=[str(d) for d in code_dict.get("dependencies", []) if d],
                notes=str(code_dict.get("notes") or ""),
                revision=revision,
            )

    import re

    html_match = re.search(r"```html\s*(.*?)\s*```", response_text, re.DOTALL)
    py_match = re.search(r"```python\s*(.*?)\s*```", response_text, re.DOTALL)
    js_match = re.search(r"```javascript\s*(.*?)\s*```", response_text, re.DOTALL)
    css_match = re.search(r"```css\s*(.*?)\s*```", response_text, re.DOTALL)

    files = []
    if html_match:
        files.append(CodeFile(path="index.html", content=html_match.group(1), language="html"))
    if css_match:
        files.append(CodeFile(path="styles.css", content=css_match.group(1), language="css"))
    if js_match:
        files.append(CodeFile(path="script.js", content=js_match.group(1), language="javascript"))
    if py_match and not files:
        files.append(CodeFile(path="main.py", content=py_match.group(1), language="python"))

    if not files:
        # Check if raw response text is HTML/CSS or plain code
        if "<html" in response_text.lower() or "<!doctype" in response_text.lower() or "<div" in response_text.lower():
            files = [CodeFile(path="index.html", content=response_text, language="html")]
        else:
            files = [
                CodeFile(
                    path="main.py",
                    content=response_text if response_text.strip() else "# Application code",
                    language="python",
                )
            ]

    return CodeArtifact(
        run_id=run_id,
        files=files,
        summary="Code implementation completed",
        revision=revision,
    )


@_app.post("/")
async def handle_task(request: Request) -> JSONResponse:
    body: dict[str, Any] = await request.json()
    run_id = body.get("run_id", str(uuid.uuid4()))
    bind_run_context(run_id, "engineer")

    action = body.get("action", "implement")
    project_id = body.get("project_id")
    round_num = body.get("round_num", 1)

    vs = get_vector_store(project_id, run_id)
    context_docs = await vs.query("code implementation", n_results=3)
    context = "\n---\n".join(context_docs) if context_docs else "No prior context."

    try:
        code = await _generate_code(
            requirements=body.get("requirements", {}),
            tech_plan=body.get("tech_plan", {}),
            run_id=run_id,
            project_id=project_id,
            context=context,
            original_request=body.get("original_request", ""),
            review_feedback=json.dumps(body.get("review", {}))[:1000] if action == "revise" else "",
            test_failures=json.dumps(body.get("test_result", {}))[:1000] if action == "fix_tests" else "",
            existing_code=body.get("code"),
            action=action,
            revision=round_num,
        )

        await vs.add(
            texts=[f"Engineer code revision {round_num}: {code.summary}"],
            metadatas=[{"agent": "engineer", "run_id": run_id, "revision": round_num}],
        )

        logger.info("engineer_task_complete", run_id=run_id, action=action, revision=round_num)
        return JSONResponse({"code": code.model_dump(), "run_id": run_id, "agent": "engineer"})

    except Exception as e:
        logger.error("engineer_task_failed", run_id=run_id, error=str(e))
        return JSONResponse({"error": str(e), "run_id": run_id, "agent": "engineer"}, status_code=500)


@_app.get("/.well-known/agent.json")
async def agent_card() -> JSONResponse:
    import json
    from pathlib import Path

    card_path = Path("docs/agent-cards/engineer.json")
    if card_path.exists():
        return JSONResponse(json.loads(card_path.read_text()))
    return JSONResponse({"name": "Engineer", "version": "1.0", "port": settings.engineer_port})


async def run_engineer_server() -> None:
    config = uvicorn.Config(
        _app,
        host=settings.agent_host,
        port=settings.engineer_port,
        log_level="warning",
    )
    server = uvicorn.Server(config)
    await server.serve()
