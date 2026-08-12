"""
tests/integration/test_trace_store.py — [v5] TraceStore integration tests.

Verifies:
- Every hop (graph AND direct_a2a) is recorded with correct hop_type
- Round numbers are preserved correctly
- Failed hops are recorded with success=False
- Thread safety (concurrent writes)
"""
from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timezone

import pytest

from app.agents.tracing import TraceStore
from app.models.agent_schemas import TraceEvent


@pytest.fixture
def store() -> TraceStore:
    """Fresh TraceStore for each test."""
    return TraceStore()


@pytest.mark.asyncio
async def test_record_and_retrieve_graph_hop(store: TraceStore):
    """Graph-driven hops are recorded with hop_type='graph'."""
    run_id = str(uuid.uuid4())
    event = TraceEvent(
        run_id=run_id,
        source_agent="orchestrator",
        target_agent="engineer",
        framework="langgraph",
        hop_type="graph",
        success=True,
        payload_summary="Initial code generation",
    )
    await store.record(event)

    trace = await store.get_trace(run_id)
    assert len(trace) == 1
    assert trace[0].hop_type == "graph"
    assert trace[0].source_agent == "orchestrator"
    assert trace[0].target_agent == "engineer"
    assert trace[0].success is True


@pytest.mark.asyncio
async def test_record_and_retrieve_direct_a2a_hop(store: TraceStore):
    """Direct A2A hops are recorded with hop_type='direct_a2a'."""
    run_id = str(uuid.uuid4())
    event = TraceEvent(
        run_id=run_id,
        source_agent="engineer",
        target_agent="research",
        framework="crewai",
        hop_type="direct_a2a",
        success=True,
        payload_summary="Engineer→Research: library recommendations",
    )
    await store.record(event)

    trace = await store.get_trace(run_id)
    assert len(trace) == 1
    assert trace[0].hop_type == "direct_a2a"
    assert trace[0].source_agent == "engineer"
    assert trace[0].target_agent == "research"


@pytest.mark.asyncio
async def test_mixed_hops_in_order(store: TraceStore):
    """Multiple hops from same run are returned in insertion order."""
    run_id = str(uuid.uuid4())

    hops = [
        ("orchestrator", "ceo", "graph", None),
        ("ceo", "cto", "graph", None),
        ("engineer", "research", "direct_a2a", None),
        ("engineer", "reviewer", "graph", 1),
        ("reviewer", "engineer", "graph", 1),
        ("engineer", "reviewer", "graph", 2),
    ]

    for src, tgt, hop_type, round_num in hops:
        event = TraceEvent(
            run_id=run_id,
            source_agent=src,
            target_agent=tgt,
            framework="langgraph",
            hop_type=hop_type,  # type: ignore[arg-type]
            round_num=round_num,
            success=True,
        )
        await store.record(event)

    trace = await store.get_trace(run_id)
    assert len(trace) == len(hops)

    # Verify ordering
    for i, (src, tgt, hop_type, round_num) in enumerate(hops):
        assert trace[i].source_agent == src
        assert trace[i].target_agent == tgt
        assert trace[i].hop_type == hop_type
        assert trace[i].round_num == round_num


@pytest.mark.asyncio
async def test_failed_hop_recorded(store: TraceStore):
    """Failed hops are recorded with success=False and error set."""
    run_id = str(uuid.uuid4())
    event = TraceEvent(
        run_id=run_id,
        source_agent="orchestrator",
        target_agent="qa",
        framework="langgraph",
        hop_type="graph",
        success=False,
        error="Agent 'qa' is currently down",
        payload_summary="BLOCKED: qa is down",
    )
    await store.record(event)

    trace = await store.get_trace(run_id)
    assert len(trace) == 1
    assert trace[0].success is False
    assert trace[0].error is not None


@pytest.mark.asyncio
async def test_run_isolation(store: TraceStore):
    """Events from different run_ids are stored separately."""
    run_a = str(uuid.uuid4())
    run_b = str(uuid.uuid4())

    await store.record(TraceEvent(run_id=run_a, source_agent="a", target_agent="b",
                                   framework="test", hop_type="graph"))
    await store.record(TraceEvent(run_id=run_b, source_agent="x", target_agent="y",
                                   framework="test", hop_type="direct_a2a"))
    await store.record(TraceEvent(run_id=run_a, source_agent="c", target_agent="d",
                                   framework="test", hop_type="graph"))

    trace_a = await store.get_trace(run_a)
    trace_b = await store.get_trace(run_b)

    assert len(trace_a) == 2
    assert len(trace_b) == 1
    assert all(e.run_id == run_a for e in trace_a)
    assert all(e.run_id == run_b for e in trace_b)


@pytest.mark.asyncio
async def test_concurrent_writes_safe(store: TraceStore):
    """Concurrent writes from multiple coroutines don't corrupt the store."""
    run_id = str(uuid.uuid4())
    n = 50

    async def write_event(i: int) -> None:
        event = TraceEvent(
            run_id=run_id,
            source_agent=f"agent_{i}",
            target_agent="target",
            framework="test",
            hop_type="graph",
        )
        await store.record(event)

    await asyncio.gather(*[write_event(i) for i in range(n)])
    trace = await store.get_trace(run_id)
    assert len(trace) == n


@pytest.mark.asyncio
async def test_clear_removes_run(store: TraceStore):
    """clear() removes all events for a run_id."""
    run_id = str(uuid.uuid4())
    await store.record(TraceEvent(run_id=run_id, source_agent="a", target_agent="b",
                                   framework="test", hop_type="graph"))
    assert len(await store.get_trace(run_id)) == 1

    await store.clear(run_id)
    assert len(await store.get_trace(run_id)) == 0


@pytest.mark.asyncio
async def test_round_numbers_preserved(store: TraceStore):
    """Negotiation round numbers are correctly stored and retrieved."""
    run_id = str(uuid.uuid4())
    for round_num in [1, 2, 3]:
        await store.record(TraceEvent(
            run_id=run_id,
            source_agent="engineer",
            target_agent="reviewer",
            framework="crewai",
            hop_type="graph",
            round_num=round_num,
        ))

    trace = await store.get_trace(run_id)
    round_nums = [e.round_num for e in trace]
    assert round_nums == [1, 2, 3]
