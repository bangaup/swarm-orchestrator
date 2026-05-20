"""SwarmAgent CLI — production entry point.

Handles argument parsing, configuration loading, logging bootstrap,
orchestrator startup, and graceful shutdown on SIGINT/SIGTERM.

Usage::

    # Start the orchestrator with a config file
    python -m swarm_agent --config config.yaml

    # Override log level and environment
    python -m swarm_agent --config config.yaml --log-level DEBUG --env production

    # Validate config and exit
    python -m swarm_agent --config config.yaml --validate
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import logging
import signal
import sys
from pathlib import Path
from typing import Sequence

from . import __version__
from .utils.config import SwarmConfig, load_config
from .utils.logging import setup_logging, get_logger, set_context

logger = logging.getLogger("swarm.main")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="swarm-agent",
        description="SwarmAgent — Multi-Agent AI Orchestration System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  swarm-agent --config config.yaml\n"
            "  swarm-agent --config config.yaml --log-level DEBUG\n"
            "  swarm-agent --validate --config config.yaml\n"
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "-c", "--config",
        type=Path,
        default=None,
        metavar="PATH",
        help="Path to YAML configuration file (env: SWARM_CONFIG_PATH).",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        default=None,
        help="Override the log level (default: from config or INFO).",
    )
    parser.add_argument(
        "--env",
        choices=["development", "staging", "production"],
        default=None,
        help="Override the environment setting.",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Load and validate the configuration, then exit.",
    )
    parser.add_argument(
        "--dashboard",
        dest="dashboard",
        default=None,
        action=argparse.BooleanOptionalAction,
        help="Enable or disable the monitoring dashboard (default: enabled).",
    )
    parser.add_argument(
        "--dashboard-port",
        type=int,
        default=None,
        metavar="PORT",
        help="Port for the monitoring dashboard (default: 8080).",
    )
    return parser


# ---------------------------------------------------------------------------
# Graceful shutdown
# ---------------------------------------------------------------------------

class ShutdownHandler:
    """Coordinate graceful shutdown across async tasks and signal handlers.

    Registers SIGINT and SIGTERM handlers that trigger ``shutdown()``,
    which cancels the running event-loop task and allows cleanup code
    (in ``finally`` blocks) to execute.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._shutdown_event = asyncio.Event()
        self._signalled = False

    def install(self) -> None:
        """Install signal handlers on the running event loop."""
        for sig in (signal.SIGINT, signal.SIGTERM):
            self._loop.add_signal_handler(
                sig,
                functools.partial(self._handle_signal, sig),
            )

    def _handle_signal(self, sig: signal.Signals) -> None:
        if self._signalled:
            # Second signal — force exit immediately
            logger.warning("Received %s again — forcing exit", sig.name)
            sys.exit(1)
        self._signalled = True
        logger.info("Received %s — initiating graceful shutdown", sig.name)
        self._shutdown_event.set()

    async def wait_for_shutdown(self) -> None:
        """Block until a shutdown signal is received."""
        await self._shutdown_event.wait()


# ---------------------------------------------------------------------------
# Bootstrap helpers
# ---------------------------------------------------------------------------

def _resolve_config(args: argparse.Namespace) -> SwarmConfig:
    """Load and return configuration, applying CLI overrides."""
    config_path = args.config

    # Allow env fallback for config path
    if config_path is None:
        import os
        env_path = os.environ.get("SWARM_CONFIG_PATH")
        if env_path:
            config_path = Path(env_path)

    cfg = load_config(config_path, apply_env=True, validate=False)

    # CLI overrides (highest priority)
    if args.log_level:
        cfg.log_level = args.log_level
    if args.env:
        cfg.environment = args.env

    # Validate final config
    errors = cfg.validate()
    if errors:
        raise ValueError(
            "Configuration validation failed:\n" + "\n".join(f"  - {e}" for e in errors)
        )

    return cfg


def _build_orchestrator(config: SwarmConfig):
    """Construct and return a fully-configured SwarmOrchestrator."""
    from .orchestration import SwarmOrchestrator
    return SwarmOrchestrator()


def _build_dashboard(config: SwarmConfig):
    """Construct the monitoring dashboard if available."""
    try:
        from .monitoring import Dashboard
        return Dashboard()
    except ImportError:
        logger.warning("Dashboard dependencies not available — skipping")
        return None


# ---------------------------------------------------------------------------
# Main async entry point
# ---------------------------------------------------------------------------

async def _async_main(args: argparse.Namespace) -> int:
    """Core async entry point: config → logging → orchestrator → serve."""
    # 1. Load configuration
    try:
        config = _resolve_config(args)
    except FileNotFoundError as exc:
        logger.error("Configuration error: %s", exc)
        return 1
    except ValueError as exc:
        logger.error("Validation error: %s", exc)
        return 1

    # 2. Early exit for --validate
    if args.validate:
        print(f"Configuration is valid: {config.config_path or '(defaults + env)'}")
        return 0

    # 3. Set up structured logging
    setup_logging(config.log_level)
    set_context(environment=config.environment, version=__version__)
    logger.info(
        "SwarmAgent %s starting (env=%s, log_level=%s)",
        __version__,
        config.environment,
        config.log_level,
    )

    # 4. Set up graceful shutdown
    loop = asyncio.get_running_loop()
    shutdown = ShutdownHandler(loop)
    shutdown.install()

    # 5. Build orchestrator
    orchestrator = _build_orchestrator(config)
    logger.info("Orchestrator initialized")

    # 6. Optionally start the dashboard
    dashboard = None
    should_dashboard = args.dashboard if args.dashboard is not None else True
    if should_dashboard:
        dashboard = _build_dashboard(config)
        if dashboard:
            try:
                await dashboard.start()
                logger.info("Monitoring dashboard started")
            except Exception:
                logger.exception("Failed to start dashboard — continuing without it")
                dashboard = None

    # 7. Run until shutdown signal
    exit_code = 0
    try:
        logger.info("SwarmAgent is ready — waiting for shutdown signal (Ctrl+C)")
        await shutdown.wait_for_shutdown()
    except asyncio.CancelledError:
        logger.info("Main task cancelled")
    except Exception:
        logger.exception("Unexpected error in main loop")
        exit_code = 1
    finally:
        # 8. Graceful teardown
        logger.info("Shutting down SwarmAgent...")
        if dashboard:
            try:
                await dashboard.stop()
                logger.info("Dashboard stopped")
            except Exception:
                logger.exception("Error stopping dashboard")
        logger.info("SwarmAgent shutdown complete")

    return exit_code


# ---------------------------------------------------------------------------
# Synchronous wrapper (for console_scripts entry point)
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point — parses args and delegates to the async main loop.

    This is the function registered as the ``swarm-agent`` console script.
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        exit_code = asyncio.run(_async_main(args))
    except KeyboardInterrupt:
        # Handle the case where the signal fires before our handler is installed
        exit_code = 130
    except Exception:
        logging.getLogger("swarm.main").exception("Fatal error")
        exit_code = 1

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
