"""
tests/integration/test_mcp_tools.py

Verifies filesystem and GitHub MCP servers respond correctly to scoped calls.
No real GitHub API calls (mocked). Real filesystem ops in a temp directory.
"""
from __future__ import annotations
import json
import pytest
from pathlib import Path
from unittest.mock import patch


@pytest.mark.asyncio
async def test_filesystem_read_write(tmp_path, mock_env_vars):
    """Filesystem MCP server can write and read files within workspace."""
    with patch("app.mcp_servers.filesystem_server.WORKSPACE_ROOT", tmp_path):
        from app.mcp_servers.filesystem_server import call_tool

        # Write a file
        write_result = await call_tool("write_file", {"path": "hello.txt", "content": "Hello, MCP!"})
        assert len(write_result) == 1
        assert "Written" in write_result[0].text

        # Read it back
        read_result = await call_tool("read_file", {"path": "hello.txt"})
        assert len(read_result) == 1
        assert read_result[0].text == "Hello, MCP!"


@pytest.mark.asyncio
async def test_filesystem_path_traversal_rejected(tmp_path, mock_env_vars):
    """Path traversal attempts are rejected with a security error."""
    with patch("app.mcp_servers.filesystem_server.WORKSPACE_ROOT", tmp_path):
        from app.mcp_servers.filesystem_server import call_tool
        result = await call_tool("read_file", {"path": "../../../etc/passwd"})
        assert len(result) == 1
        assert "Security error" in result[0].text or "error" in result[0].text.lower()


@pytest.mark.asyncio
async def test_filesystem_list_directory(tmp_path, mock_env_vars):
    """Filesystem MCP server lists directory contents."""
    (tmp_path / "file1.py").write_text("x=1")
    (tmp_path / "subdir").mkdir()
    with patch("app.mcp_servers.filesystem_server.WORKSPACE_ROOT", tmp_path):
        from app.mcp_servers.filesystem_server import call_tool
        result = await call_tool("list_directory", {"path": "."})
        assert len(result) == 1
        assert "file1.py" in result[0].text


@pytest.mark.asyncio
async def test_github_mcp_get_file_not_found(mock_env_vars):
    """GitHub MCP server handles 404 gracefully."""
    import httpx
    import respx
    with respx.mock:
        respx.get(
            "https://api.github.com/repos/test-user/test-repo/contents/nonexistent.txt?ref=main"
        ).respond(404, json={"message": "Not Found"})
        with patch("app.mcp_servers.github_server.settings") as mock_settings:
            mock_settings.github_api_url = "https://api.github.com"
            mock_settings.github_repo = "test-user/test-repo"
            mock_settings.github_pat = "test-pat"
            from app.mcp_servers.github_server import call_tool
            result = await call_tool("get_file", {"repo": "test-user/test-repo", "path": "nonexistent.txt"})
            assert "not found" in result[0].text.lower() or "Not Found" in result[0].text
