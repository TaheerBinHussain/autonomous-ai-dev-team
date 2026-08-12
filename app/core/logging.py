"""
app/core/logging.py — Structured JSON logging via structlog.
Every log entry can be tagged with run_id and agent_name for trace correlation.
"""
from __future__ import annotations

import logging
import sys

import structlog
from structlog.types import EventDict, WrappedLogger


def _add_severity(
    logger: WrappedLogger, method_name: str, event_dict: EventDict
) -> EventDict:
    """Map structlog level names to standard severity strings."""
    level = event_dict.get("level", method_name).upper()
    event_dict["severity"] = level
    return event_dict


def configure_logging(log_level: str = "INFO") -> None:
    """Call once at startup (app/main.py) to configure structlog."""
    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso"),
        _add_severity,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.processors.JSONRenderer(),
        ],
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # Configure stdlib logging to route through structlog
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, log_level.upper(), logging.INFO),
    )


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Get a structlog logger. Optionally bind run_id/agent_name context."""
    return structlog.get_logger(name)


def bind_run_context(run_id: str, agent_name: str | None = None) -> None:
    """Bind run_id (and optionally agent_name) to the current async context.

    Call this at the start of each request handler / agent task so that all
    log lines emitted during that context automatically include run_id.
    """
    ctx: dict[str, str] = {"run_id": run_id}
    if agent_name:
        ctx["agent_name"] = agent_name
    structlog.contextvars.bind_contextvars(**ctx)


def clear_run_context() -> None:
    """Clear contextvars at end of request."""
    structlog.contextvars.clear_contextvars()
