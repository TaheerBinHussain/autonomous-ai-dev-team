"""
app/mcp_servers/github_server.py — MCP GitHub API server.

Wraps GitHub REST API calls via httpx + GITHUB_PAT.
Used by:
  - Agents needing GitHub operations (commit code, read files)
  - persistence.py for memory snapshot commit/restore

Tools exposed: get_file, create_or_update_file, list_directory, commit_file

Note: This is a Python MCP server (no Node.js dependency) built on the
`mcp` Python SDK. It calls the GitHub API directly via httpx.

Security: binds 127.0.0.1 only (enforced at the network level via entrypoint).
"""

from __future__ import annotations

import base64
from typing import Any

import httpx
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

from app.core.config import settings
from app.core.logging import get_logger
from app.core.retry import with_retry_http

logger = get_logger(__name__)

app = Server("digitalSofts-github")

_HEADERS = {
    "Authorization": f"Bearer {settings.github_pat}",
    "Accept": "application/vnd.github.v3+json",
    "X-GitHub-Api-Version": "2022-11-28",
    "Content-Type": "application/json",
}


@with_retry_http
async def _gh_get(url: str) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.get(url, headers=_HEADERS)
        resp.raise_for_status()
        return resp.json()  # type: ignore[return-value]


@with_retry_http
async def _gh_put(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.put(url, headers=_HEADERS, json=payload)
        resp.raise_for_status()
        return resp.json()  # type: ignore[return-value]


def _file_url(repo: str, path: str) -> str:
    return f"{settings.github_api_url}/repos/{repo}/contents/{path}"


@app.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="get_file",
            description="Get a file's content from a GitHub repository.",
            inputSchema={
                "type": "object",
                "properties": {
                    "repo": {"type": "string", "description": "owner/repo"},
                    "path": {"type": "string", "description": "File path in the repo"},
                    "ref": {"type": "string", "description": "Branch/commit (default: main)", "default": "main"},
                },
                "required": ["repo", "path"],
            },
        ),
        Tool(
            name="create_or_update_file",
            description="Create or update a file in a GitHub repository.",
            inputSchema={
                "type": "object",
                "properties": {
                    "repo": {"type": "string", "description": "owner/repo"},
                    "path": {"type": "string", "description": "File path in the repo"},
                    "content": {"type": "string", "description": "File content (plain text)"},
                    "message": {"type": "string", "description": "Commit message"},
                    "branch": {"type": "string", "description": "Branch name (default: main)", "default": "main"},
                },
                "required": ["repo", "path", "content", "message"],
            },
        ),
        Tool(
            name="list_directory",
            description="List files/directories in a GitHub repo path.",
            inputSchema={
                "type": "object",
                "properties": {
                    "repo": {"type": "string", "description": "owner/repo"},
                    "path": {"type": "string", "description": "Directory path (default: root)", "default": ""},
                    "ref": {"type": "string", "description": "Branch/commit (default: main)", "default": "main"},
                },
                "required": ["repo"],
            },
        ),
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    try:
        repo = arguments.get("repo", settings.github_repo)

        if name == "get_file":
            path = arguments["path"]
            ref = arguments.get("ref", "main")
            url = _file_url(repo, path) + f"?ref={ref}"
            try:
                data = await _gh_get(url)
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 404:
                    return [TextContent(type="text", text=f"File not found: {path}")]
                raise
            raw_content = base64.b64decode(data["content"]).decode("utf-8")
            return [TextContent(type="text", text=raw_content)]

        elif name == "create_or_update_file":
            path = arguments["path"]
            content = arguments["content"]
            message = arguments["message"]
            branch = arguments.get("branch", "main")
            url = _file_url(repo, path)

            # Check if file exists to get its SHA (required for updates)
            sha: str | None = None
            try:
                existing = await _gh_get(url + f"?ref={branch}")
                sha = existing.get("sha")
            except httpx.HTTPStatusError as e:
                if e.response.status_code != 404:
                    raise

            payload: dict[str, Any] = {
                "message": message,
                "content": base64.b64encode(content.encode()).decode(),
                "branch": branch,
            }
            if sha:
                payload["sha"] = sha

            await _gh_put(url, payload)
            action = "Updated" if sha else "Created"
            return [TextContent(type="text", text=f"{action} {path} in {repo}")]

        elif name == "list_directory":
            path = arguments.get("path", "")
            ref = arguments.get("ref", "main")
            url = _file_url(repo, path) if path else f"{settings.github_api_url}/repos/{repo}/contents?ref={ref}"
            if path:
                url += f"?ref={ref}"
            try:
                items = await _gh_get(url)
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 404:
                    return [TextContent(type="text", text="Directory not found")]
                raise
            if not isinstance(items, list):
                return [TextContent(type="text", text="Not a directory")]
            lines = [f"{item['type'].upper():5s}  {item['name']}" for item in items]
            return [TextContent(type="text", text="\n".join(lines) or "(empty)")]

        else:
            return [TextContent(type="text", text=f"Unknown tool: {name}")]

    except Exception as e:
        logger.error("github_tool_error", tool=name, error=str(e))
        return [TextContent(type="text", text=f"GitHub MCP error: {e}")]


async def run_github_server() -> None:
    """Entry point called by entrypoint.py."""
    logger.info("github_mcp_server_starting", repo=settings.github_repo)
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())
