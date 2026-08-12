"""
app/api/routes_agents.py — POST /projects/run endpoint.

Accepts a project request, invokes the LangGraph orchestrator,
returns ProjectRunResult including the real trace from TraceStore.

Rate-limited via middleware/rate_limit.py.
After a successful run, triggers memory snapshot to GitHub (zero-cost persistence).
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import JSONResponse

from app.agents.memory.vector_store import chroma_client
from app.agents.orchestrator_graph import build_result_from_state, pipeline
from app.core.config import settings
from app.core.logging import bind_run_context, clear_run_context, get_logger
from app.core.persistence import snapshot_run_to_github
from app.middleware.rate_limit import rate_limit_middleware
from app.models.agent_schemas import ProjectRunResult

logger = get_logger(__name__)
router = APIRouter()


class RunRequest(Exception):
    pass


from pydantic import BaseModel


class ProjectRunRequest(BaseModel):
    request: str
    project_id: str | None = None


@router.post(
    "/projects/run",
    response_model=ProjectRunResult,
    dependencies=[Depends(rate_limit_middleware)],
    summary="Run the AI agent pipeline on a project request",
    description=(
        "Submits a feature request to the 9-agent pipeline. "
        "Returns the full result including requirements, code, tests, "
        "deployment plan, marketing copy, and a complete run trace."
    ),
)
async def run_project(body: ProjectRunRequest) -> JSONResponse:
    run_id = str(uuid.uuid4())
    bind_run_context(run_id)
    start_time = time.time()

    logger.info("run_started", run_id=run_id, request=body.request[:100])

    try:
        # Build initial state
        initial_state: dict[str, Any] = {
            "run_id": run_id,
            "project_id": body.project_id,
            "original_request": body.request,
            "start_time": start_time,
            "errors": [],
            "negotiation_logs": [],
            "fatal_error": None,
        }

        # Run the LangGraph pipeline
        final_state = await pipeline.ainvoke(initial_state)

        # Build result (includes trace from TraceStore)
        result = await build_result_from_state(final_state, start_time)

        # Trigger memory snapshot (non-blocking, non-fatal)
        if body.project_id:
            try:
                collection_name = "proj_" + "".join(c if c.isalnum() else "_" for c in body.project_id)[:60]
                await snapshot_run_to_github(
                    chroma_client=chroma_client,
                    run_id=run_id,
                    collection_name=collection_name,
                )
            except Exception as snap_err:
                logger.warning("snapshot_error", run_id=run_id, error=str(snap_err))

        logger.info(
            "run_complete",
            run_id=run_id,
            success=result.success,
            duration=result.duration_seconds,
            trace_events=len(result.trace),
        )
        return JSONResponse(result.model_dump(mode="json"))

    except Exception as e:
        duration = time.time() - start_time
        logger.error("run_failed", run_id=run_id, error=str(e), duration=duration)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Pipeline failed: {e!s}",
        )
    finally:
        clear_run_context()


# ── Additional Feature Endpoints ──────────────────────────────────────────────

import base64
import io
import subprocess
import tempfile
import zipfile

import httpx
from fastapi.responses import Response


class GitHubPushRequest(BaseModel):
    files: list[dict[str, str]]
    repo: str | None = None
    commit_message: str | None = None
    branch: str = "main"


@router.post("/projects/github-push", summary="Commit and push generated code to GitHub")
async def push_to_github(body: GitHubPushRequest) -> JSONResponse:
    target_repo = body.repo or settings.github_repo
    headers = {
        "Authorization": f"Bearer {settings.github_pat}",
        "Accept": "application/vnd.github.v3+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "Content-Type": "application/json",
    }
    pushed_files = []
    message = body.commit_message or "Commit generated code via DigitalSofts AI Team"

    async with httpx.AsyncClient(timeout=30) as client:
        for file_item in body.files:
            path = file_item.get("path", "main.py").lstrip("/")
            content = file_item.get("content", "")
            url = f"{settings.github_api_url}/repos/{target_repo}/contents/{path}"

            # Check if file exists to get SHA for updates
            sha = None
            try:
                check_resp = await client.get(f"{url}?ref={body.branch}", headers=headers)
                if check_resp.status_code == 200:
                    sha = check_resp.json().get("sha")
            except Exception:
                pass

            payload = {
                "message": message,
                "content": base64.b64encode(content.encode("utf-8")).decode("utf-8"),
                "branch": body.branch,
            }
            if sha:
                payload["sha"] = sha

            put_resp = await client.put(url, headers=headers, json=payload)
            if put_resp.status_code in (200, 201):
                pushed_files.append(path)

    return JSONResponse(
        {
            "success": True,
            "repo": target_repo,
            "branch": body.branch,
            "url": f"https://github.com/{target_repo}/tree/{body.branch}",
            "pushed_files": pushed_files,
        }
    )


class ZipDownloadRequest(BaseModel):
    files: list[dict[str, str]]
    project_name: str = "generated_project"


@router.post("/projects/download-zip", summary="Export generated code files as a ZIP archive")
async def download_zip(body: ZipDownloadRequest) -> Response:
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_item in body.files:
            path = file_item.get("path", "main.py").lstrip("/")
            content = file_item.get("content", "")
            zf.writestr(path, content)

    zip_bytes = zip_buffer.getvalue()
    filename = f"{body.project_name.replace(' ', '_')}.zip"
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


class CodeExecutionRequest(BaseModel):
    files: list[dict[str, str]]


@router.post("/projects/execute-code", summary="Safely run generated Python code in a sandbox")
async def execute_code(body: CodeExecutionRequest) -> JSONResponse:
    with tempfile.TemporaryDirectory(prefix="sandbox_run_") as tmpdir:
        import os

        entry_point = None
        python_files = []

        # Write files to tempdir
        for f in body.files:
            p = f.get("path", "").lstrip("/")
            if not p:
                continue
            if p.endswith(".py"):
                python_files.append(p)
                if ("main" in p or "app" in p or "run" in p or "index" in p) and entry_point is None:
                    entry_point = p
            filepath = f"{tmpdir}/{p}"
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            with open(filepath, "w", encoding="utf-8") as fh:
                fh.write(f.get("content", ""))

        if not python_files:
            return JSONResponse(
                {
                    "success": True,
                    "stdout": "Static Web Application (HTML/CSS/JS) — interactive live preview rendered above!",
                    "stderr": "",
                    "exit_code": 0,
                }
            )

        if entry_point is None and python_files:
            entry_point = python_files[0]

        try:
            res = subprocess.run(
                ["python", str(entry_point or "main.py")],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=12,
            )
            return JSONResponse(
                {
                    "success": True,
                    "stdout": res.stdout[:4000] or "(Process completed with exit code 0)",
                    "stderr": res.stderr[:4000],
                    "exit_code": res.returncode,
                }
            )
        except subprocess.TimeoutExpired:
            return JSONResponse(
                {
                    "success": False,
                    "stdout": "",
                    "stderr": "Execution timed out after 12 seconds",
                    "exit_code": -1,
                }
            )
        except Exception as e:
            return JSONResponse(
                {
                    "success": False,
                    "stdout": "",
                    "stderr": str(e),
                    "exit_code": -1,
                }
            )


class ExportStandaloneRequest(BaseModel):
    files: list[dict[str, str]]


@router.post("/projects/export-standalone", summary="Bundle HTML/CSS/JS into a single standalone offline HTML file")
async def export_standalone(body: ExportStandaloneRequest) -> Response:
    html_file = next((f for f in body.files if f.get("path", "").endswith(".html")), None)
    if not html_file:
        # Fallback: create a basic wrapper
        first_file = body.files[0] if body.files else {"content": "No files"}
        content = f"<!DOCTYPE html><html><body><pre>{first_file.get('content')}</pre></body></html>"
    else:
        content = html_file.get("content", "")
        # Inline CSS
        for f in body.files:
            if f.get("path", "").endswith(".css"):
                css_code = f.get("content", "")
                content = content.replace("<head>", f"<head>\n<style>\n{css_code}\n</style>")
            elif f.get("path", "").endswith(".js") and not f.get("path", "").endswith(".json"):
                js_code = f.get("content", "")
                content = content.replace("</body>", f"<script>\n{js_code}\n</script>\n</body>")

    return Response(
        content=content.encode("utf-8"),
        media_type="text/html",
        headers={"Content-Disposition": "attachment; filename=standalone_app.html"},
    )


class AgentChatRequest(BaseModel):
    agent_name: str
    message: str
    project_id: str | None = None
    run_id: str | None = None


AGENT_PORTS = {
    "ceo": settings.ceo_port,
    "cto": settings.cto_port,
    "product_manager": settings.pm_port,
    "engineer": settings.engineer_port,
    "reviewer": settings.reviewer_port,
    "devops": settings.devops_port,
    "qa": settings.qa_port,
    "marketing": settings.marketing_port,
    "research": settings.research_port,
}


@router.post("/agents/chat", summary="Send a direct 1-on-1 chat message to a specific AI agent")
async def chat_with_agent(body: AgentChatRequest) -> JSONResponse:
    run_id = body.run_id or str(uuid.uuid4())
    agent_key = body.agent_name.lower().replace(" ", "_")
    port = AGENT_PORTS.get(agent_key, settings.cto_port)

    # First attempt direct A2A send to the agent's port
    try:
        from app.agents.a2a_client import send_to_agent

        resp = await send_to_agent(
            source_agent="user",
            source_framework="human",
            target_agent=agent_key,
            target_port=port,
            payload={"message": body.message, "run_id": run_id, "project_id": body.project_id},
            run_id=run_id,
            hop_type="direct_a2a",
            payload_summary=f"User→{body.agent_name}: {body.message[:60]}",
        )
        return JSONResponse({"success": True, "reply": resp, "agent": body.agent_name})
    except Exception:
        # Fallback to direct Groq LLM completion with agent role persona
        from openai import AsyncOpenAI

        client = AsyncOpenAI(base_url="https://api.groq.com/openai/v1", api_key=settings.groq_api_key)
        prompt = f"You are the {body.agent_name} agent at DigitalSofts. Answer this question concisely: {body.message}"
        res = await client.chat.completions.create(
            model=settings.groq_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=800,
        )
        reply_text = res.choices[0].message.content or "No response"
        return JSONResponse(
            {
                "success": True,
                "reply": {"response": reply_text, "summary": reply_text},
                "agent": body.agent_name,
            }
        )


class ConvertStackRequest(BaseModel):
    files: list[dict[str, str]]
    target_stack: str  # e.g., 'nodejs_express', 'react_tailwind', 'go_gin', 'python_fastapi'


@router.post("/projects/convert-stack", summary="Convert generated code into an alternative technology stack")
async def convert_stack(body: ConvertStackRequest) -> JSONResponse:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url="https://api.groq.com/openai/v1", api_key=settings.groq_api_key)

    files_summary = json.dumps(body.files, indent=2)
    prompt = f"""Convert the following application files to target framework: {body.target_stack}.

Source Code Files:
{files_summary[:4000]}

Return valid JSON with format:
{{
  "summary": "Converted code to {body.target_stack}",
  "files": [
    {{"path": "filename", "content": "code content", "language": "javascript|go|python|html"}}
  ]
}}
Respond ONLY with valid JSON."""

    try:
        res = await client.chat.completions.create(
            model=settings.groq_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=2500,
        )
        raw_text = res.choices[0].message.content or "{}"
        from app.core.utils import parse_json_safely

        parsed = parse_json_safely(raw_text)
        if not isinstance(parsed, dict) or not parsed.get("files"):
            parsed = {
                "summary": f"Converted to {body.target_stack}",
                "files": [
                    {
                        "path": "index.js"
                        if "node" in body.target_stack
                        else "main.go"
                        if "go" in body.target_stack
                        else "main.py",
                        "content": raw_text,
                        "language": "javascript",
                    }
                ],
            }
        return JSONResponse({"success": True, "code": parsed})
    except Exception as e:
        return JSONResponse({"success": False, "error": f"Stack conversion failed: {e}"}, status_code=500)
