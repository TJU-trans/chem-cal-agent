"""Agent entrypoint supporting offline demo, Google ADK, and OpenAI-compatible modes."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import get_config, set_config
from .tools import knowledge, structures, vasp

SYSTEM_INSTRUCTION = (
    "You are a computational chemistry and materials science assistant operating over structured MCP tools.\n"
    "Rules:\n"
    "1. Validate structure inputs and check system_type ('bulk' | 'slab' | 'molecule') before any calculation.\n"
    "2. Never use ISIF=3 on slab or molecule systems; enforce ISIF=2 and kz=1 for slabs.\n"
    "3. Never fabricate energies or report unconverged outputs as success; stop and report status='failed_convergence'.\n"
    "4. Always use deterministic tools for unit conversion and adsorption/formation energy arithmetic.\n"
    "5. Include method parameters, convergence state, sign conventions, and units in every final answer."
)


def _find_default_nioh2_cif() -> Path:
    candidates = [
        Path("data/structures/NiOH2_beta.cif"),
        Path(__file__).resolve().parents[2] / "data" / "structures" / "NiOH2_beta.cif",
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError("Could not locate data/structures/NiOH2_beta.cif")


def run_offline_demo(
    work_dir: str = "work/demo",
    cleanup: bool = False,
) -> Dict[str, Any]:
    """Execute a complete, deterministic offline workflow on pure beta-Ni(OH)2.

    Requires zero API keys, zero HPC cluster, and zero unpublished data.
    """
    cfg = get_config()
    cfg.mode = "mock"
    cfg.work_dir = Path(work_dir)
    cfg.db_path = Path(work_dir) / "demo_knowledge.db"
    set_config(cfg)
    knowledge.reset_knowledge_context()

    wdir = Path(work_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    cif_path = str(_find_default_nioh2_cif())

    trace: List[Dict[str, Any]] = []

    def _record(step: str, res: Dict[str, Any]) -> Dict[str, Any]:
        trace.append({"step": step, "status": res.get("status"), "message": res.get("message")})
        if res.get("status") not in ("ok", "submitted"):
            raise RuntimeError(f"Demo step '{step}' failed: {res}")
        return res

    sc = _record(
        "1_make_supercell",
        structures.make_supercell_structure(cif_path, [2, 2, 1], str(wdir / "nioh2_2x2x1.cif")),
    )
    slab = _record(
        "2_build_surface_slab",
        structures.build_surface_slab(sc["structure_file"], [0, 0, 1], layers=2, vacuum=15.0, output_file=str(wdir / "nioh2_001_slab.cif")),
    )
    oh = _record(
        "3_build_adsorbate_OH",
        structures.build_molecule_structure("OH", output_file=str(wdir / "oh.xyz")),
    )
    ads_sys = _record(
        "4_place_adsorbate",
        structures.build_surface_adsorbate(
            slab["structure_file"], oh["structure_file"], shift=None, height=2.1, output_file=str(wdir / "nioh2_oh.cif")
        ),
    )
    rec = _record(
        "5_recommend_parameters",
        knowledge.recommend_calculation_parameters(
            composition="Ni(OH)2", crystal_structure="trigonal", calculation_type="optimization", system_type="slab"
        ),
    )
    # Async mock lifecycle: submit -> status -> parse
    sub_slab = _record(
        "6_submit_slab_opt",
        vasp.vasp_submit_job(
            slab["structure_file"],
            calculation_type="relaxation",
            system_type="slab",
            calculation_id="nioh2_slab_opt",
            work_dir=str(wdir / "vasp"),
            isif=2,
            mode="mock",
        ),
    )
    _record("7_check_slab_status", vasp.vasp_check_job_status(sub_slab["calc_dir"], mode="mock"))
    res_slab = _record("8_parse_slab_result", vasp.vasp_parse_results(sub_slab["calc_dir"], mode="mock"))

    res_ads = _record(
        "9_opt_adsorbate_complex",
        vasp.vasp_structure_optimization(
            ads_sys["structure_file"], calculation_dir=str(wdir / "vasp" / "nioh2_oh_opt"), system_type="slab", mode="mock"
        ),
    )
    res_mol = _record(
        "10_scf_isolated_OH",
        vasp.vasp_scf_calculation(
            oh["structure_file"], calculation_dir=str(wdir / "vasp" / "oh_scf"), system_type="molecule", mode="mock"
        ),
    )
    e_ads = _record(
        "11_compute_adsorption_energy",
        vasp.calculate_adsorption_energy(
            e_complex=res_ads["final_energy_ev"],
            e_substrate=res_slab["final_energy_ev"],
            e_adsorbate=res_mol["final_energy_ev"],
            energy_units="eV",
        ),
    )
    wf = _record(
        "12_extract_work_function",
        vasp.extract_work_function(
            slab["structure_file"],
            calculation_dir=str(wdir / "vasp" / "nioh2_slab_opt"),
            fermi_energy_ev=res_slab["fermi_energy_ev"],
            plot_file=str(wdir / "nioh2_wf.png"),
            mode="mock",
        ),
    )
    _record(
        "13_store_computation",
        knowledge.import_computational_results(sub_slab["calc_dir"], material_id="beta_NiOH2_001", calculation_type="DFT_mock"),
    )
    kb = _record("14_update_knowledge_base", knowledge.update_knowledge_base())

    summary = {
        "status": "ok",
        "mode": "mock",
        "structure": cif_path,
        "recommended_isif": rec["parameters"]["ISIF"]["recommended_value"],
        "slab_energy_ev": res_slab["final_energy_ev"],
        "complex_energy_ev": res_ads["final_energy_ev"],
        "oh_energy_ev": res_mol["final_energy_ev"],
        "adsorption_energy_ev": e_ads["e_ads_ev"],
        "work_function_ev": wf["work_function_ev"],
        "knowledge_base_counts": kb["table_counts"],
        "steps_completed": len(trace),
        "trace": trace,
    }
    if cleanup and wdir.exists():
        knowledge.reset_knowledge_context()
        shutil.rmtree(wdir, ignore_errors=True)
    return summary


def build_adk_agent() -> Any:
    """Build a Google ADK LlmAgent connected to the configured MCP_SERVER_URL.

    Requires optional dependencies: `pip install chem-cal-agent[adk]`.
    """
    cfg = get_config()
    try:
        from google.adk.agents import LlmAgent  # type: ignore[import-not-found]
        from google.adk.models.lite_llm import LiteLlm  # type: ignore[import-not-found]
        from google.adk.tools.mcp_tool.mcp_toolset import (  # type: ignore[import-not-found]
            MCPToolset,
            SseConnectionParams,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Google ADK mode requires optional packages. Install with: pip install 'chem-cal-agent[adk]'"
        ) from exc

    toolset = MCPToolset(connection_params=SseConnectionParams(url=cfg.mcp_server_url))
    return LlmAgent(
        model=LiteLlm(model=cfg.llm_model),
        name="chem_cal_agent",
        description="General-purpose computational chemistry and materials science MCP agent.",
        instruction=SYSTEM_INSTRUCTION,
        tools=[toolset],
    )


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="chem-cal-agent runner")
    parser.add_argument("--demo", action="store_true", help="Run offline end-to-end demo on beta-Ni(OH)2")
    parser.add_argument("--work-dir", default="work/demo", help="Working directory for demo outputs")
    parser.add_argument("--cleanup", action="store_true", help="Remove demo artifacts after printing summary")
    args = parser.parse_args(argv)

    if args.demo:
        summary = run_offline_demo(work_dir=args.work_dir, cleanup=args.cleanup)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    print(
        "No run mode flag specified.\n"
        "  • Run offline demo (no API key needed):  python -m chem_cal_agent.agent --demo\n"
        "  • Start MCP server:                      python -m chem_cal_agent.server --mode mock --transport sse"
    )


if __name__ == "__main__":
    main()
