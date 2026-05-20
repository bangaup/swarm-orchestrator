"""SwarmAgent utility package.

Re-exports the public API of all utility modules for convenient importing::

    from src.utils import SwarmConfig, load_config, get_logger, AgentError
"""

from src.utils.config import ConfigWatcher, SwarmConfig, load_config
from src.utils.exceptions import (
    AgentError,
    CommunicationError,
    ProviderError,
    SwarmError,
    TaskError,
)
from src.utils.logging import (
    JSONFormatter,
    clear_context,
    get_logger,
    set_context,
    set_task_context,
    setup_logging,
)

__all__ = [
    # config
    "SwarmConfig",
    "ConfigWatcher",
    "load_config",
    # exceptions
    "SwarmError",
    "AgentError",
    "TaskError",
    "CommunicationError",
    "ProviderError",
    # logging
    "JSONFormatter",
    "setup_logging",
    "get_logger",
    "set_context",
    "clear_context",
    "set_task_context",
]
