"""Structured logging for SwarmAgent.

Provides JSON-formatted log output with automatic context injection,
agent-scoped loggers, and adjustable log levels.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
import time
from contextvars import ContextVar
from typing import Any

# ---------------------------------------------------------------------------
# Context management (contextvars for async-safe, per-task state)
# ---------------------------------------------------------------------------
_log_context: ContextVar[dict[str, Any]] = ContextVar("log_context", default={})

_context_lock = threading.Lock()
_global_context: dict[str, Any] = {}


def set_context(**kwargs: Any) -> None:
    """Set global log context key-value pairs injected into every record."""
    with _context_lock:
        _global_context.update(kwargs)


def clear_context(*keys: str) -> None:
    """Remove specific keys from global context, or clear all if none given."""
    with _context_lock:
        if keys:
            for k in keys:
                _global_context.pop(k, None)
        else:
            _global_context.clear()


def set_task_context(**kwargs: Any) -> None:
    """Set per-task (async-local) context. Automatically scoped to current task."""
    _log_context.set({**_log_context.get(), **kwargs})


def get_effective_context() -> dict[str, Any]:
    """Merge global + task-local context (task-local wins on collision)."""
    with _context_lock:
        merged = {**_global_context}
    merged.update(_log_context.get())
    return merged


# ---------------------------------------------------------------------------
# JSON Formatter
# ---------------------------------------------------------------------------
class JSONFormatter(logging.Formatter):
    """Emit each log record as a single JSON line.

    Output fields:
        timestamp, level, logger, message, plus any keys from context or extra.
    """

    def format(self, record: logging.LogRecord) -> str:  # noqa: A003
        log_entry: dict[str, Any] = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        # Merge context
        ctx = get_effective_context()
        if ctx:
            log_entry["context"] = ctx

        # Attach any extra fields passed via logger.info("msg", extra={...})
        standard = logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys()
        extras = {k: v for k, v in record.__dict__.items() if k not in standard}
        if extras:
            log_entry["extra"] = extras

        if record.exc_info and record.exc_info[0] is not None:
            log_entry["exception"] = self.formatException(record.exc_info)

        if record.stack_info:
            log_entry["stack"] = record.stack_info

        return json.dumps(log_entry, default=str, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Agent-scoped logger factory
# ---------------------------------------------------------------------------
_agent_loggers: dict[str, logging.Logger] = {}


def get_logger(
    name: str,
    *,
    agent_id: str | None = None,
    level: int | str = logging.DEBUG,
) -> logging.Logger:
    """Return (and cache) a logger scoped to an agent or module.

    If *agent_id* is provided, the logger name becomes ``swarm.agent.<agent_id>``
    and ``agent_id`` is automatically injected into every log record context.

    Args:
        name: Base logger name (typically ``__name__``).
        agent_id: Optional agent identifier for scoping.
        level: Log level (int or string like "DEBUG").

    Returns:
        A configured ``logging.Logger`` instance.
    """
    logger_name = f"swarm.agent.{agent_id}" if agent_id else f"swarm.{name}"

    if logger_name in _agent_loggers:
        return _agent_loggers[logger_name]

    logger = logging.getLogger(logger_name)

    if isinstance(level, str):
        level = logging.getLevelName(level.upper())
    logger.setLevel(level)

    # Avoid duplicate handlers when get_logger is called multiple times
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(JSONFormatter())
        logger.addHandler(handler)

    logger.propagate = False  # prevent double-emit to root

    if agent_id:
        # Wrap the logger so every call automatically includes agent_id in context
        logger = _AgentLoggerAdapter(logger, {"agent_id": agent_id})

    _agent_loggers[logger_name] = logger  # type: ignore[assignment]
    return logger  # type: ignore[return-value]


class _AgentLoggerAdapter:
    """Thin wrapper that injects ``agent_id`` into context for every log call.

    Implements the same public interface as ``logging.Logger`` so it can be
    used as a drop-in replacement.
    """

    def __init__(self, logger: logging.Logger, extra: dict[str, Any]) -> None:
        self._logger = logger
        self._extra = extra

    # Proxy all standard log methods
    def _log(self, level: int, msg: str, *args: Any, **kwargs: Any) -> None:
        with _context_lock:
            merged = {**_global_context, **self._extra}
        token = _log_context.set({**_log_context.get(), **merged})
        try:
            self._logger.log(level, msg, *args, **kwargs)
        finally:
            _log_context.reset(token)

    def debug(self, msg: str, *a: Any, **kw: Any) -> None:
        self._log(logging.DEBUG, msg, *a, **kw)

    def info(self, msg: str, *a: Any, **kw: Any) -> None:
        self._log(logging.INFO, msg, *a, **kw)

    def warning(self, msg: str, *a: Any, **kw: Any) -> None:
        self._log(logging.WARNING, msg, *a, **kw)

    def error(self, msg: str, *a: Any, **kw: Any) -> None:
        self._log(logging.ERROR, msg, *a, **kw)

    def critical(self, msg: str, *a: Any, **kw: Any) -> None:
        self._log(logging.CRITICAL, msg, *a, **kw)

    def exception(self, msg: str, *a: Any, **kw: Any) -> None:
        kw.setdefault("exc_info", True)
        self._log(logging.ERROR, msg, *a, **kw)

    def setLevel(self, level: int | str) -> None:  # noqa: N802
        self._logger.setLevel(level)

    @property
    def level(self) -> int:
        return self._logger.level

    @property
    def name(self) -> str:
        return self._logger.name

    @property
    def handlers(self) -> list[logging.Handler]:
        return self._logger.handlers

    def isEnabledFor(self, level: int) -> bool:  # noqa: N802
        return self._logger.isEnabledFor(level)

    def addHandler(self, handler: logging.Handler) -> None:  # noqa: N802
        self._logger.addHandler(handler)

    def removeHandler(self, handler: logging.Handler) -> None:  # noqa: N802
        self._logger.removeHandler(handler)


# ---------------------------------------------------------------------------
# Convenience setup
# ---------------------------------------------------------------------------
def setup_logging(
    level: int | str = logging.INFO,
    *,
    stream: Any = sys.stderr,
) -> None:
    """Configure the root ``swarm`` logger with a JSON handler.

    Call once at application startup.
    """
    if isinstance(level, str):
        level = logging.getLevelName(level.upper())

    root = logging.getLogger("swarm")
    root.setLevel(level)

    if not root.handlers:
        handler = logging.StreamHandler(stream)
        handler.setFormatter(JSONFormatter(datefmt="%Y-%m-%dT%H:%M:%S%z"))
        root.addHandler(handler)

    root.propagate = False
