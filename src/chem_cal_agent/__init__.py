"""General-purpose, dual-mode computational chemistry MCP agent toolkit."""

from .config import AgentConfig, ExecutionMode, get_config, set_config

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "AgentConfig",
    "ExecutionMode",
    "get_config",
    "set_config",
]
