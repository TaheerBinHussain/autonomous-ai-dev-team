"""
app/agents/reflection.py — Shared one-round self-critique helper.

Reflection is disabled to avoid consuming Groq TPM quota on every agent call.
The function is kept as a no-op passthrough so all callers still compile.
"""

from __future__ import annotations

from app.core.logging import get_logger

logger = get_logger(__name__)


async def reflect_on_output(
    *,
    agent_name: str,
    role_description: str,
    draft_output: str,
    task_description: str,
    run_id: str,
    _depth: int = 0,
) -> str:
    """Passthrough — reflection disabled to conserve Groq quota and reduce latency."""
    return draft_output
