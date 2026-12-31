"""MCP Server entrypoint compatible with MCP SDK v2, v1 (FastMCP), and DP-Agent."""

from __future__ import annotations

import argparse
import inspect
import logging
from typing import Any, Callable, List, Optional, Tuple

from .config import get_config, set_config
from .tools import ALL_TOOL_FUNCTIONS


def _instantiate_server(name: str, host: str, port: int) -> Tuple[Any, str]:
    """Instantiate the best available MCP server backend without hard version lock."""
    # 1. MCP SDK v2 (MCPServer)
    try:
        from mcp.server.mcpserver import MCPServer

        sig = inspect.signature(MCPServer.__init__)
        kwargs: dict[str, Any] = {"name": name}
        if "host" in sig.parameters:
            kwargs["host"] = host
        if "port" in sig.parameters:
            kwargs["port"] = port
        if "instructions" in sig.parameters:
            kwargs["instructions"] = (
                "Computational chemistry & materials science MCP server. "
                "All tools use JSON-native schemas and enforce physical/convergence guardrails."
            )
        return MCPServer(**kwargs), "mcp-v2:MCPServer"
    except ImportError:
        pass

    # 2. MCP SDK v1 (FastMCP)
    try:
        from mcp.server.fastmcp import FastMCP  # type: ignore[import-not-found]

        sig = inspect.signature(FastMCP.__init__)
        kwargs = {"name": name}
        if "host" in sig.parameters:
            kwargs["host"] = host
        if "port" in sig.parameters:
            kwargs["port"] = port
        return FastMCP(**kwargs), "mcp-v1:FastMCP"
    except ImportError:
        pass

    # 3. Optional DP-Agent CalculationMCPServer
    try:
        from dp.agent.server import CalculationMCPServer  # type: ignore[import-not-found]

        return CalculationMCPServer(name, host=host, port=port), "dp-agent:CalculationMCPServer"
    except ImportError as exc:
        raise RuntimeError(
            "No supported MCP server backend found. Install `mcp>=1.0.0`."
        ) from exc


def create_mcp_server(
    name: str = "chem-cal-agent-server",
    host: Optional[str] = None,
    port: Optional[int] = None,
    tools: Optional[List[Callable[..., Any]]] = None,
) -> Tuple[Any, str]:
    """Create an MCP server instance and register all domain tools."""
    cfg = get_config()
    eff_host = host or cfg.mcp_host
    eff_port = port if port is not None else cfg.mcp_port
    server, backend = _instantiate_server(name=name, host=eff_host, port=eff_port)

    tool_list = tools if tools is not None else ALL_TOOL_FUNCTIONS
    for fn in tool_list:
        server.tool()(fn)
    return server, backend


def list_registered_tools(server: Any) -> List[str]:
    """Return registered tool names across MCP v1/v2 server implementations."""
    # MCP v2 stores tools inside _tool_manager._tools or provides list_tools()
    tm = getattr(server, "_tool_manager", None)
    if tm is not None and hasattr(tm, "_tools"):
        return sorted(tm._tools.keys())
    if hasattr(server, "tools") and isinstance(server.tools, dict):
        return sorted(server.tools.keys())
    return [fn.__name__ for fn in ALL_TOOL_FUNCTIONS]


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    cfg = get_config()
    parser = argparse.ArgumentParser(description="chem-cal-agent MCP Server")
    parser.add_argument("--mode", choices=["mock", "replay", "real"], default=cfg.mode)
    parser.add_argument("--host", default=cfg.mcp_host)
    parser.add_argument("--port", type=int, default=cfg.mcp_port)
    parser.add_argument(
        "--transport",
        choices=["stdio", "sse", "streamable-http"],
        default=cfg.mcp_transport,
    )
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO))
    cfg = get_config()
    cfg.mode = args.mode
    cfg.mcp_host = args.host
    cfg.mcp_port = args.port
    cfg.mcp_transport = args.transport
    set_config(cfg)

    server, backend = create_mcp_server(host=args.host, port=args.port)
    logging.info(
        "Starting chem-cal-agent MCP server (%s) | mode=%s | transport=%s | %s:%s | tools=%d",
        backend,
        cfg.mode,
        cfg.mcp_transport,
        cfg.mcp_host,
        cfg.mcp_port,
        len(ALL_TOOL_FUNCTIONS),
    )

    run_sig = inspect.signature(server.run)
    run_kwargs: dict[str, Any] = {"transport": args.transport}
    if "host" in run_sig.parameters:
        run_kwargs["host"] = args.host
    if "port" in run_sig.parameters:
        run_kwargs["port"] = args.port
    server.run(**run_kwargs)


if __name__ == "__main__":
    main()
