"""
app/mcp_servers/filesystem_server.py — MCP filesystem server.

Exposes read_file, write_file, list_directory tools.
Scoped to the workspace directory — rejects any path traversal attempts.
Runs as an asyncio task in the main process (127.0.0.1 only).

Security model: all paths are resolved and checked against WORKSPACE_ROOT.
Path traversal (e.g. ../../etc/passwd) is rejected with an error, not silently ignored.
"""
from __future__ import annotations

import os
from pathlib import Path

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import (
    CallToolResult,
    TextContent,
    Tool,
)

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

# Absolute workspace root — all paths must be within this
WORKSPACE_ROOT = Path(settings.workspace_dir).resolve()

# Ensure it exists
WORKSPACE_ROOT.mkdir(parents=True, exist_ok=True)

app = Server("digitalSofts-filesystem")


def _safe_resolve(relative_path: str) -> Path:
    """Resolve a relative path within the workspace. Raises ValueError on traversal."""
    target = (WORKSPACE_ROOT / relative_path).resolve()
    # Check the resolved path is still under workspace root
    target.relative_to(WORKSPACE_ROOT)  # raises ValueError if outside
    return target


@app.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="read_file",
            description="Read the contents of a file within the workspace directory.",
            inputSchema={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path within workspace (e.g. 'src/main.py')",
                    }
                },
                "required": ["path"],
            },
        ),
        Tool(
            name="write_file",
            description="Write content to a file within the workspace directory. Creates parent dirs.",
            inputSchema={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path within workspace"},
                    "content": {"type": "string", "description": "File content to write"},
                },
                "required": ["path", "content"],
            },
        ),
        Tool(
            name="list_directory",
            description="List files and directories within a workspace path.",
            inputSchema={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path within workspace (default: '.')",
                        "default": ".",
                    }
                },
            },
        ),
        Tool(
            name="delete_file",
            description="Delete a file within the workspace directory.",
            inputSchema={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path within workspace"}
                },
                "required": ["path"],
            },
        ),
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    try:
        if name == "read_file":
            path = _safe_resolve(arguments["path"])
            if not path.exists():
                return [TextContent(type="text", text=f"Error: file not found: {arguments['path']}")]
            content = path.read_text(encoding="utf-8")
            return [TextContent(type="text", text=content)]

        elif name == "write_file":
            path = _safe_resolve(arguments["path"])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(arguments["content"], encoding="utf-8")
            return [TextContent(type="text", text=f"Written {len(arguments['content'])} bytes to {arguments['path']}")]

        elif name == "list_directory":
            dir_path = _safe_resolve(arguments.get("path", "."))
            if not dir_path.exists():
                return [TextContent(type="text", text=f"Error: path not found: {arguments.get('path', '.')}")]
            entries = []
            for item in sorted(dir_path.iterdir()):
                kind = "DIR" if item.is_dir() else "FILE"
                entries.append(f"{kind}  {item.relative_to(WORKSPACE_ROOT)}")
            return [TextContent(type="text", text="\n".join(entries) or "(empty)")]

        elif name == "delete_file":
            path = _safe_resolve(arguments["path"])
            if not path.exists():
                return [TextContent(type="text", text=f"Error: file not found: {arguments['path']}")]
            path.unlink()
            return [TextContent(type="text", text=f"Deleted: {arguments['path']}")]

        else:
            return [TextContent(type="text", text=f"Unknown tool: {name}")]

    except ValueError as e:
        # Path traversal attempt
        logger.warning("path_traversal_attempt", path=arguments.get("path"), error=str(e))
        return [TextContent(type="text", text=f"Security error: path outside workspace: {e}")]
    except Exception as e:
        logger.error("filesystem_tool_error", tool=name, error=str(e))
        return [TextContent(type="text", text=f"Error: {e}")]


async def run_filesystem_server() -> None:
    """Entry point called by entrypoint.py."""
    logger.info("filesystem_mcp_server_starting", workspace=str(WORKSPACE_ROOT))
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())
