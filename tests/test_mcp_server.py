"""Tests for MCP server creation, tool registration, and JSON-native signatures."""

import inspect
from typing import Any, get_args, get_origin

from chem_cal_agent.agent import run_offline_demo
from chem_cal_agent.server import create_mcp_server, list_registered_tools
from chem_cal_agent.tools import ALL_TOOL_FUNCTIONS

_ALLOWED_BASE_TYPES = (str, int, float, bool, list, dict, type(None), Any)


def _is_json_annotation(ann: Any) -> bool:
    if ann is inspect.Parameter.empty or ann is Any:
        return True
    if isinstance(ann, str):
        # Forward-ref string annotations (from `from __future__ import annotations`)
        forbidden = ("Structure", "Kpoints", "Atoms", "Path", "Outcar", "Chgcar")
        return not any(tok in ann for tok in forbidden)
    if ann in _ALLOWED_BASE_TYPES:
        return True
    origin = get_origin(ann)
    if origin is not None:
        return all(_is_json_annotation(arg) for arg in get_args(ann))
    return False


def test_all_tool_signatures_are_json_native():
    for fn in ALL_TOOL_FUNCTIONS:
        sig = inspect.signature(fn)
        for pname, param in sig.parameters.items():
            assert _is_json_annotation(param.annotation), (
                f"Tool {fn.__name__} parameter '{pname}' has non-JSON annotation: {param.annotation!r}"
            )


def test_mcp_server_registers_all_tools():
    server, backend = create_mcp_server(name="test-chem-server")
    names = list_registered_tools(server)
    assert backend
    assert len(names) == len(ALL_TOOL_FUNCTIONS)
    assert "vasp_submit_job" in names
    assert "calculate_adsorption_energy" in names
    assert "build_surface_adsorbate" in names


def test_offline_demo_runs_end_to_end(tmp_path):
    summary = run_offline_demo(work_dir=str(tmp_path / "demo"), cleanup=True)
    assert summary["status"] == "ok"
    assert summary["steps_completed"] == 14
    assert summary["recommended_isif"] == 2
