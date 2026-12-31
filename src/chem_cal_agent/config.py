"""Runtime configuration and execution mode management."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

from dotenv import load_dotenv

ExecutionMode = Literal["mock", "replay", "real"]

VALID_MODES = ("mock", "replay", "real")


def _normalize_mode(raw: Optional[str]) -> ExecutionMode:
    value = (raw or "mock").strip().lower()
    if value not in VALID_MODES:
        raise ValueError(f"Unsupported CHEM_AGENT_MODE={raw!r}. Choose from {VALID_MODES}.")
    return value  # type: ignore[return-value]


@dataclass
class AgentConfig:
    """Centralized configuration for chem-cal-agent."""

    mode: ExecutionMode = "mock"
    work_dir: Path = field(default_factory=lambda: Path("work"))
    db_path: Path = field(default_factory=lambda: Path("work/chemistry_knowledge.db"))
    replay_cache_path: Path = field(default_factory=lambda: Path("work/tool_replay_cache.json"))
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 50002
    mcp_transport: Literal["stdio", "sse", "streamable-http"] = "sse"
    mcp_server_url: str = "http://127.0.0.1:50002/sse"
    llm_model: str = "deepseek/deepseek-chat"
    llm_base_url: str = ""
    llm_api_key: str = ""
    slurm_submit_cmd: str = "sbatch"
    slurm_status_cmd: str = "squeue"

    @classmethod
    def from_env(cls) -> "AgentConfig":
        load_dotenv(override=False)
        mode = _normalize_mode(os.getenv("CHEM_AGENT_MODE", "mock"))
        work_dir = Path(os.getenv("CHEM_WORK_DIR", "work"))
        db_path = Path(os.getenv("CHEM_DB_PATH", str(work_dir / "chemistry_knowledge.db")))
        replay_cache = Path(
            os.getenv("CHEM_REPLAY_CACHE", str(work_dir / "tool_replay_cache.json"))
        )
        host = os.getenv("MCP_HOST", "127.0.0.1")
        port = int(os.getenv("MCP_PORT", "50002"))
        transport_raw = os.getenv("MCP_TRANSPORT", "sse").strip().lower()
        if transport_raw not in ("stdio", "sse", "streamable-http"):
            transport_raw = "sse"
        server_url = os.getenv("MCP_SERVER_URL", f"http://{host}:{port}/sse")
        return cls(
            mode=mode,
            work_dir=work_dir,
            db_path=db_path,
            replay_cache_path=replay_cache,
            mcp_host=host,
            mcp_port=port,
            mcp_transport=transport_raw,  # type: ignore[arg-type]
            mcp_server_url=server_url,
            llm_model=os.getenv("LLM_MODEL", "deepseek/deepseek-chat"),
            llm_base_url=os.getenv("LLM_BASE_URL", ""),
            llm_api_key=os.getenv("LLM_API_KEY", ""),
            slurm_submit_cmd=os.getenv("SLURM_SUBMIT_CMD", "sbatch"),
            slurm_status_cmd=os.getenv("SLURM_STATUS_CMD", "squeue"),
        )


_GLOBAL_CONFIG: Optional[AgentConfig] = None


def get_config() -> AgentConfig:
    """Return the active global configuration (lazy-loaded from environment)."""
    global _GLOBAL_CONFIG
    if _GLOBAL_CONFIG is None:
        _GLOBAL_CONFIG = AgentConfig.from_env()
    return _GLOBAL_CONFIG


def set_config(config: AgentConfig) -> None:
    """Override the active global configuration (useful for CLI flags and tests)."""
    global _GLOBAL_CONFIG
    _GLOBAL_CONFIG = config
