"""
app/agents/tracing.py — In-process TraceStore [v5].

Writes every agent hop to a keyed in-memory structure at the moment it happens.
Used by:
  - a2a_client.py   → records "direct_a2a" hops
  - orchestrator_graph.py → records "graph" hops
  - routes_agents.py → reads the full trace for a run_id to populate ProjectRunResult

Thread/async-safe via asyncio.Lock.
No external service — all in-process.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict

from app.core.logging import get_logger
from app.models.agent_schemas import TraceEvent

logger = get_logger(__name__)


class TraceStore:
    """Singleton in-process trace store. Keyed by run_id → ordered list of TraceEvent."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._store: dict[str, list[TraceEvent]] = defaultdict(list)

    async def record(self, event: TraceEvent) -> None:
        """Append a TraceEvent to the run's trace list. Called at the moment the hop happens."""
        async with self._lock:
            self._store[event.run_id].append(event)
        logger.debug(
            "trace_recorded",
            run_id=event.run_id,
            source=event.source_agent,
            target=event.target_agent,
            hop_type=event.hop_type,
            round_num=event.round_num,
            success=event.success,
        )

    async def get_trace(self, run_id: str) -> list[TraceEvent]:
        """Return a snapshot copy of all events for a run_id."""
        async with self._lock:
            return list(self._store.get(run_id, []))

    async def clear(self, run_id: str) -> None:
        """Remove trace data for a completed run (optional cleanup)."""
        async with self._lock:
            self._store.pop(run_id, None)

    async def get_all_run_ids(self) -> list[str]:
        """Return all run IDs currently in the store (for debugging)."""
        async with self._lock:
            return list(self._store.keys())


# Singleton — import this everywhere
trace_store = TraceStore()
