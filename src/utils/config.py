"""Configuration management for SwarmAgent.

Supports:
    - YAML file loading
    - Environment variable overrides (``SWARM_`` prefix)
    - Pydantic-style validation via a dataclass schema
    - Hot-reload via file-system watching (optional)
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger("swarm.config")

# ---------------------------------------------------------------------------
# Lazy YAML import – PyYAML is expected but we fail gracefully.
# ---------------------------------------------------------------------------
try:
    import yaml
except ModuleNotFoundError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Configuration schema
# ---------------------------------------------------------------------------
@dataclass
class SwarmConfig:
    """Top-level configuration for the SwarmAgent system.

    Each field maps to a YAML key (``snake_case``) or an environment variable
    prefixed with ``SWARM_`` (``UPPER_CASE``).

    Defaults are intentionally permissive so the system boots out-of-the-box.
    """

    # --- Core ---
    project_name: str = "SwarmAgent"
    environment: str = "development"  # development | staging | production
    debug: bool = False

    # --- Logging ---
    log_level: str = "INFO"

    # --- Agents ---
    max_agents: int = 10
    agent_timeout: float = 300.0  # seconds
    agent_heartbeat_interval: float = 10.0

    # --- Provider ---
    provider_name: str = "openai"
    provider_api_key: str = ""
    provider_model: str = "gpt-4o"
    provider_base_url: str = ""
    provider_max_retries: int = 3
    provider_request_timeout: float = 60.0

    # --- Task queue ---
    max_queue_size: int = 1000
    task_max_retries: int = 3
    task_retry_delay: float = 5.0

    # --- Communication ---
    message_bus_url: str = ""
    rpc_timeout: float = 30.0

    # --- Paths ---
    config_path: str = ""
    data_dir: str = "/var/lib/swarm-agent"

    def validate(self) -> list[str]:
        """Return a list of validation error strings (empty = valid)."""
        errors: list[str] = []
        if self.max_agents < 1:
            errors.append("max_agents must be >= 1")
        if self.agent_timeout <= 0:
            errors.append("agent_timeout must be > 0")
        if self.environment not in ("development", "staging", "production"):
            errors.append(
                f"environment must be development|staging|production, got {self.environment!r}"
            )
        if self.provider_max_retries < 0:
            errors.append("provider_max_retries must be >= 0")
        if self.max_queue_size < 1:
            errors.append("max_queue_size must be >= 1")
        if self.task_max_retries < 0:
            errors.append("task_max_retries must be >= 0")
        return errors


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------
_ENV_PREFIX = "SWARM_"


def _env_key(field_name: str) -> str:
    """Convert a dataclass field name to its env-var equivalent."""
    return _ENV_PREFIX + field_name.upper()


def _cast(value: str, target_type: type) -> Any:
    """Cast a string env value to the type expected by the dataclass."""
    if target_type is bool:
        return value.lower() in ("1", "true", "yes", "on")
    if target_type is float:
        return float(value)
    if target_type is int:
        return int(value)
    return value


def _apply_env(cfg: SwarmConfig) -> SwarmConfig:
    """Override config fields from environment variables."""
    for fld in SwarmConfig.__dataclass_fields__.values():
        env_val = os.environ.get(_env_key(fld.name))
        if env_val is not None:
            setattr(cfg, fld.name, _cast(env_val, fld.type))
    return cfg


def _apply_yaml(cfg: SwarmConfig, data: dict[str, Any]) -> SwarmConfig:
    """Override config fields from a parsed YAML dict (flat or nested)."""
    flat: dict[str, Any] = {}
    for section, values in data.items():
        if isinstance(values, dict):
            for k, v in values.items():
                flat[k] = v
        else:
            flat[section] = values

    for fld in SwarmConfig.__dataclass_fields__.values():
        if fld.name in flat:
            setattr(cfg, fld.name, flat[fld.name])
    return cfg


def load_config(
    path: str | Path | None = None,
    *,
    apply_env: bool = True,
    validate: bool = True,
) -> SwarmConfig:
    """Load configuration from YAML file + environment variables.

    Priority (highest wins): environment variables > YAML values > defaults.

    Args:
        path: Path to a YAML configuration file. If *None*, only env/defaults
              are used.
        apply_env: Whether to overlay environment variables.
        validate: Whether to run validation and raise on errors.

    Returns:
        A fully populated ``SwarmConfig`` instance.

    Raises:
        FileNotFoundError: If *path* is given but does not exist.
        ValueError: If *validate* is True and the config fails validation.
    """
    cfg = SwarmConfig()

    if path is not None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Config file not found: {p}")
        cfg.config_path = str(p.resolve())

        if yaml is None:
            raise ImportError(
                "PyYAML is required to load YAML config files. "
                "Install it with: pip install pyyaml"
            )
        with open(p) as fh:
            data = yaml.safe_load(fh) or {}
        cfg = _apply_yaml(cfg, data)

    if apply_env:
        cfg = _apply_env(cfg)

    if validate:
        errors = cfg.validate()
        if errors:
            raise ValueError("Configuration validation failed:\n" + "\n".join(errors))

    logger.info("Configuration loaded", extra={"config_path": str(path)})
    return cfg


# ---------------------------------------------------------------------------
# Hot-reload watcher (optional)
# ---------------------------------------------------------------------------
class ConfigWatcher:
    """Watch a YAML config file for changes and reload automatically.

    Usage::

        watcher = ConfigWatcher("/path/to/config.yaml", on_change=my_callback)
        watcher.start()
        ...
        watcher.stop()

    The watcher runs in a daemon thread and polls the file's mtime every
    *interval* seconds.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        interval: float = 5.0,
        on_change: Callable[[SwarmConfig], None] | None = None,
        apply_env: bool = True,
    ) -> None:
        self._path = Path(path)
        self._interval = interval
        self._on_change = on_change
        self._apply_env = apply_env
        self._current: SwarmConfig | None = None
        self._last_mtime: float = 0.0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def config(self) -> SwarmConfig | None:
        """The most recently loaded config, or *None* before first load."""
        return self._current

    def _poll(self) -> None:
        while not self._stop_event.is_set():
            try:
                mtime = self._path.stat().st_mtime
                if mtime != self._last_mtime:
                    self._last_mtime = mtime
                    self._current = load_config(
                        self._path, apply_env=self._apply_env
                    )
                    logger.info("Config hot-reloaded", extra={"path": str(self._path)})
                    if self._on_change and self._current:
                        self._on_change(self._current)
            except Exception:
                logger.exception("Config hot-reload failed")
            self._stop_event.wait(self._interval)

    def start(self) -> None:
        """Start watching in a background daemon thread."""
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        logger.info("ConfigWatcher started", extra={"path": str(self._path)})

    def stop(self) -> None:
        """Stop the watcher thread."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=self._interval + 1)
        logger.info("ConfigWatcher stopped")
