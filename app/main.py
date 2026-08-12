"""
app/main.py — FastAPI application entry point.

Registers routes, starts all 9 agent servers + MCP servers via lifespan,
restores memory snapshots from GitHub on cold start.

Routes:
  GET  /health          — overall health check
  GET  /health/agents   — per-agent up/down status + restart counts [v5]
  POST /projects/run    — main pipeline endpoint
  GET  /static/*        — serves the single-page UI
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes_agents import router as agents_router
from app.core.config import settings
from app.core.logging import configure_logging, get_logger

configure_logging(log_level="DEBUG" if settings.environment == "development" else "INFO")
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """FastAPI lifespan: startup and shutdown."""
    logger.info("startup_begin", environment=settings.environment)

    # Restore memory snapshots from GitHub on cold start
    try:
        from app.agents.memory.vector_store import chroma_client
        from app.core.persistence import restore_snapshots_on_startup

        await restore_snapshots_on_startup(chroma_client)
    except Exception as e:
        logger.warning("snapshot_restore_failed", error=str(e))

    # Start all 9 A2A agent servers (fails loud if any port conflicts)
    from app.entrypoint import start_all_agents

    await start_all_agents()

    logger.info("startup_complete")
    yield

    # Shutdown
    logger.info("shutdown_begin")
    from app.entrypoint import stop_all_agents

    await stop_all_agents()
    logger.info("shutdown_complete")


app = FastAPI(
    title="DigitalSofts AI Employee Agent Team",
    description=(
        "9-agent AI team that communicates over the A2A protocol, "
        "orchestrated by LangGraph, using 5 frameworks per agent group."
    ),
    version="5.0.0",
    lifespan=lifespan,
)

# ── Routes ────────────────────────────────────────────────────────────────────
app.include_router(agents_router)


@app.get("/health", tags=["Health"])
async def health() -> JSONResponse:
    """Overall health check."""
    from app.core.supervisor import get_all_statuses

    statuses = get_all_statuses()
    all_up = all(s.status == "up" for s in statuses.values())
    return JSONResponse(
        {
            "status": "healthy" if all_up else "degraded",
            "environment": settings.environment,
            "agents_up": sum(1 for s in statuses.values() if s.status == "up"),
            "agents_total": len(statuses),
        }
    )


@app.get("/health/agents", tags=["Health"])
async def health_agents() -> JSONResponse:
    """Per-agent up/down status and restart counts [v5]."""
    from app.core.supervisor import get_all_statuses

    statuses = get_all_statuses()
    return JSONResponse(
        {
            name: {
                "status": s.status,
                "restart_count": s.restart_count,
                "last_error": s.last_error,
            }
            for name, s in statuses.items()
        }
    )


# ── Static UI ─────────────────────────────────────────────────────────────────
from fastapi.responses import FileResponse


@app.get("/", tags=["UI"])
async def root() -> FileResponse:
    return FileResponse("app/static/index.html")


app.mount("/static", StaticFiles(directory="app/static"), name="static")
