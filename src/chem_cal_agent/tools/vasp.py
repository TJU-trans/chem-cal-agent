"""Dual-mode VASP tools with async SLURM lifecycle, physics guardrails, and convergence gates.

Key fixes over legacy implementation:
1. All MCP parameters are JSON-native (no pymatgen Structure/Kpoints memory objects).
2. Async lifecycle split into `vasp_submit_job` -> `vasp_check_job_status` -> `vasp_parse_results`
   with a single consistent working directory `{work_dir}/{calculation_id}/{subdir}`.
3. Physics guardrails block unsafe `ISIF!=2` on `slab` and `molecule` systems.
4. Hard convergence gate: unconverged or unparseable OUTCAR returns
   `status="failed_convergence"` and `final_energy_ev=None` (NEVER `0.0` + `"success"`).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase.io import read, write

from ..config import get_config
from ..knowledge.data_input import DataInputProcessor
from ..replay import ReplayCache
from ..schemas import (
    EV_TO_KCAL_MOL,
    EV_TO_KJ_MOL,
    HA_TO_EV,
    HA_TO_KCAL_MOL,
    check_min_interatomic_distance,
    ensure_parent_dir,
    error_response,
    failed_convergence_response,
    invalid_input_response,
    ok_response,
    resolve_existing_file,
    submitted_response,
    validate_relaxation_parameters,
)

_SUBDIR_MAP = {
    "relaxation": "rlx",
    "optimization": "rlx",
    "scf": "scf",
    "dos": "dos",
    "aimd": "aimd",
    "work_function": "wf",
}


def _active_mode(mode_override: Optional[str] = None) -> str:
    return (mode_override or get_config().mode).strip().lower()


def _job_dir(work_dir: str, calculation_id: str, calculation_type: str) -> Path:
    subdir = _SUBDIR_MAP.get(calculation_type.strip().lower(), "calc")
    return Path(work_dir) / calculation_id / subdir


def _deterministic_mock_energy(atoms: Any, encut: float) -> float:
    # Deterministic, physically plausible pseudo-energy for offline testing
    sym_weights = {"Ni": -5.48, "O": -4.92, "H": -3.39, "C": -7.85, "Mn": -8.90, "Fe": -8.25, "Co": -7.05}
    base = sum(sym_weights.get(s, -4.5) for s in atoms.get_chemical_symbols())
    encut_corr = (encut - 520.0) * 1e-4
    return round(float(base + encut_corr), 6)


def _write_incar_text(incar: Dict[str, Any]) -> str:
    lines = []
    for k, v in incar.items():
        if isinstance(v, bool):
            val_str = ".TRUE." if v else ".FALSE."
        else:
            val_str = str(v)
        lines.append(f"{k} = {val_str}")
    return "\n".join(lines) + "\n"


def _write_mock_outcar(calc_dir: Path, energy_ev: float, encut: float, fermi_ev: float = -1.25, converged: bool = True) -> Path:
    calc_dir.mkdir(parents=True, exist_ok=True)
    outcar = calc_dir / "OUTCAR"
    status_line = (
        " reached required accuracy - stopping structural energy minimisation\n"
        if converged
        else " aborting loop because EDIFF is reached? NO - max steps exceeded\n"
    )
    text = (
        f" vasp.mock.0.2.0\n"
        f"   ENCUT  =  {encut:.1f} eV\n"
        f"   free  energy   TOTEN  =      {energy_ev:.8f} eV\n"
        f"   energy  without entropy =    {energy_ev:.8f}  energy(sigma->0) =    {energy_ev:.8f}\n"
        f"   E-fermi :  {fermi_ev:.4f}     XC(G=0):  0.0000\n"
        f"{status_line}"
    )
    outcar.write_text(text, encoding="utf-8")
    return outcar


def vasp_submit_job(
    structure_path: str,
    calculation_type: str = "relaxation",
    system_type: str = "bulk",
    calculation_id: str = "vasp_job_001",
    work_dir: str = "work/vasp_jobs",
    encut: float = 520.0,
    ediff: float = 1e-6,
    kpoints_mesh: Optional[List[int]] = None,
    ismear: int = 0,
    sigma: float = 0.05,
    nsw: int = 100,
    ibrion: int = 2,
    isif: int = 3,
    extra_incar: Optional[Dict[str, Any]] = None,
    mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Prepare VASP inputs and submit a job asynchronously (dual-mode).

    Args:
        structure_path: Path to input structure file (CIF, POSCAR, etc.).
        calculation_type: One of 'relaxation', 'scf', 'dos', 'aimd', 'work_function'.
        system_type: 'bulk', 'slab', or 'molecule' (enforces ISIF and K-point safety!).
        calculation_id: Unique job identifier.
        work_dir: Parent directory for calculation subdirectories.
        encut: Plane-wave cutoff energy (eV).
        ediff: Electronic convergence threshold (eV).
        kpoints_mesh: Optional [kx, ky, kz]. Defaults to safe mesh for system_type.
        ismear: Smearing scheme (0=Gaussian, 1=Methfessel-Paxton).
        sigma: Smearing width (eV).
        nsw: Maximum ionic steps (0 for static SCF/DOS).
        ibrion: Ionic relaxation algorithm (-1 static, 2 CG, 0 MD).
        isif: Stress/cell relaxation flag (MUST be 2 for slab/molecule!).
        extra_incar: Optional extra INCAR tags.
        mode: Override runtime mode ('mock', 'replay', 'real').
    """
    run_mode = _active_mode(mode)
    path = resolve_existing_file(structure_path)
    if path is None:
        return invalid_input_response(
            "FILE_NOT_FOUND",
            f"Structure file not found: {structure_path}",
            "Provide an existing CIF/POSCAR path.",
            mode=run_mode,
        )

    atoms = read(str(path))
    if atoms.cell.rank < 3:
        if system_type == "molecule":
            atoms.set_cell([15.0, 15.0, 15.0])
            atoms.center()
            atoms.set_pbc(True)
        else:
            return invalid_input_response(
                "MISSING_SIMULATION_CELL",
                f"Structure '{structure_path}' has no 3D periodic cell (rank={atoms.cell.rank}).",
                "Provide a periodic structure (CIF/POSCAR) or set system_type='molecule' to auto-wrap in a 15 A vacuum box.",
                mode=run_mode,
            )

    dist_err = check_min_interatomic_distance(atoms, threshold_angstrom=0.4)
    if dist_err:
        return invalid_input_response(
            "ATOM_OVERLAP",
            dist_err,
            "Fix overlapping coordinates before submitting a VASP calculation.",
            mode=run_mode,
        )

    if calculation_type.lower() in ("relaxation", "optimization"):
        guard = validate_relaxation_parameters(system_type, isif)
        if guard is not None:
            guard["mode"] = run_mode
            return guard

    if kpoints_mesh is None:
        if system_type == "molecule":
            kpoints_mesh = [1, 1, 1]
        elif system_type == "slab":
            kpoints_mesh = [4, 4, 1]
        else:
            kpoints_mesh = [6, 6, 6]
    elif len(kpoints_mesh) != 3 or any(k < 1 for k in kpoints_mesh):
        return invalid_input_response(
            "INVALID_KPOINTS",
            f"Invalid kpoints_mesh: {kpoints_mesh}",
            "Provide 3 positive integers such as [4, 4, 1].",
            mode=run_mode,
        )
    elif system_type == "slab" and kpoints_mesh[2] != 1:
        return invalid_input_response(
            "UNSAFE_SLAB_KPOINTS",
            f"Slab calculation received kpoints_mesh={kpoints_mesh} with kz != 1.",
            "Set kz=1 along the vacuum direction for surface slabs.",
            mode=run_mode,
        )

    calc_dir = _job_dir(work_dir, calculation_id, calculation_type)
    calc_dir.mkdir(parents=True, exist_ok=True)

    is_static = calculation_type.lower() in ("scf", "dos", "work_function")
    incar: Dict[str, Any] = {
        "SYSTEM": calculation_id,
        "ENCUT": float(encut),
        "EDIFF": float(ediff),
        "ISMEAR": int(ismear),
        "SIGMA": float(sigma),
        "NSW": 0 if is_static else int(nsw),
        "IBRION": -1 if is_static else int(ibrion),
        "ISIF": 2 if system_type in ("slab", "molecule") else int(isif),
        "ALGO": "Normal",
        "NELM": 100,
    }
    if extra_incar:
        incar.update(extra_incar)

    write(str(calc_dir / "POSCAR"), atoms, format="vasp")
    (calc_dir / "INCAR").write_text(_write_incar_text(incar), encoding="utf-8")
    (calc_dir / "KPOINTS").write_text(
        f"Automatic mesh\n0\nGamma\n{kpoints_mesh[0]} {kpoints_mesh[1]} {kpoints_mesh[2]}\n0 0 0\n",
        encoding="utf-8",
    )

    meta = {
        "calculation_id": calculation_id,
        "calculation_type": calculation_type,
        "system_type": system_type,
        "calc_dir": str(calc_dir),
        "kpoints_mesh": kpoints_mesh,
        "incar": incar,
        "mode": run_mode,
    }

    if run_mode == "real":
        submit_script = None
        for name in ("submit.sh", "run.sh", "slurm.sh"):
            cand = calc_dir / name
            if cand.is_file():
                submit_script = cand
                break
        if submit_script is None:
            return error_response(
                "SLURM_SCRIPT_MISSING",
                f"No SLURM script (submit.sh/run.sh/slurm.sh) found in {calc_dir}.",
                mode=run_mode,
                fix_hint="Place your cluster submit.sh in the calculation directory and resubmit.",
                calc_dir=str(calc_dir),
            )
        cmd = get_config().slurm_submit_cmd
        try:
            proc = subprocess.run([cmd, str(submit_script)], cwd=str(calc_dir), capture_output=True, text=True)
        except FileNotFoundError:
            return error_response(
                "SLURM_NOT_AVAILABLE",
                f"Scheduler command '{cmd}' not found on this machine.",
                mode=run_mode,
                fix_hint="Use CHEM_AGENT_MODE=mock locally or run on a SLURM-enabled cluster.",
            )
        if proc.returncode != 0:
            return error_response("SLURM_SUBMIT_FAILED", proc.stderr.strip() or "sbatch failed", mode=run_mode)
        job_id = proc.stdout.strip().split()[-1]
        meta["job_id"] = job_id
        (calc_dir / "job_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return submitted_response(
            f"VASP {calculation_type} job submitted to SLURM (job_id={job_id}).",
            mode=run_mode,
            job_id=job_id,
            calculation_id=calculation_id,
            calc_dir=str(calc_dir),
            kpoints_mesh=kpoints_mesh,
            isif=incar["ISIF"],
        )

    # Mock / Replay mode: write synthetic CONTCAR & converged OUTCAR so full async loop works locally
    job_id = f"mock-{calculation_id}"
    energy = _deterministic_mock_energy(atoms, encut)
    write(str(calc_dir / "CONTCAR"), atoms, format="vasp")
    _write_mock_outcar(calc_dir, energy_ev=energy, encut=encut, converged=True)
    meta["job_id"] = job_id
    meta["mock_status"] = "COMPLETED"
    (calc_dir / "job_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return submitted_response(
        f"[MOCK] VASP {calculation_type} inputs generated and queued (job_id={job_id}).",
        mode=run_mode,
        job_id=job_id,
        calculation_id=calculation_id,
        calc_dir=str(calc_dir),
        kpoints_mesh=kpoints_mesh,
        isif=incar["ISIF"],
    )


def vasp_check_job_status(
    calc_dir: str,
    job_id: Optional[str] = None,
    mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Check the status of an asynchronously submitted VASP job."""
    run_mode = _active_mode(mode)
    cdir = Path(calc_dir)
    if not cdir.is_dir():
        return invalid_input_response(
            "DIR_NOT_FOUND",
            f"Calculation directory does not exist: {calc_dir}",
            "Pass the exact calc_dir returned by vasp_submit_job.",
            mode=run_mode,
        )

    meta_path = cdir / "job_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    jid = job_id or meta.get("job_id", "unknown")

    if run_mode == "real":
        cmd = get_config().slurm_status_cmd
        try:
            proc = subprocess.run([cmd, "-j", str(jid), "-h", "-o", "%T"], capture_output=True, text=True)
            state = proc.stdout.strip() or ("COMPLETED" if (cdir / "OUTCAR").is_file() else "UNKNOWN")
        except FileNotFoundError:
            state = "COMPLETED" if (cdir / "OUTCAR").is_file() else "UNKNOWN"
        return ok_response(
            f"Job {jid} state: {state}.",
            mode=run_mode,
            job_id=str(jid),
            job_state=state,
            calc_dir=str(cdir),
        )

    state = meta.get("mock_status", "COMPLETED" if (cdir / "OUTCAR").is_file() else "PENDING")
    return ok_response(
        f"[MOCK] Job {jid} state: {state}.",
        mode=run_mode,
        job_id=str(jid),
        job_state=state,
        calc_dir=str(cdir),
    )


def vasp_parse_results(
    calc_dir: str,
    output_cif: Optional[str] = None,
    mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Parse VASP OUTCAR/CONTCAR with a hard convergence gate.

    Never fabricates final_energy=0.0 or reports success when OUTCAR is missing,
    corrupted, or unconverged.
    """
    run_mode = _active_mode(mode)
    cdir = Path(calc_dir)
    outcar = cdir / "OUTCAR"
    if not outcar.is_file():
        return error_response(
            "OUTCAR_NOT_FOUND",
            f"OUTCAR not found in '{calc_dir}'.",
            mode=run_mode,
            fix_hint="Verify the job completed via vasp_check_job_status before parsing results.",
        )

    summary = DataInputProcessor.parse_outcar_summary(outcar)
    if summary["final_energy_ev"] is None:
        return failed_convergence_response(
            "OUTCAR_PARSE_FAILED",
            "Could not extract a valid energy from OUTCAR; refusing to emit placeholder 0.0 eV.",
            "Inspect OUTCAR/stdout for crash or premature termination.",
            mode=run_mode,
            calc_dir=str(cdir),
            converged=False,
            final_energy_ev=None,
        )

    if not summary["converged"]:
        return failed_convergence_response(
            "VASP_NOT_CONVERGED",
            "OUTCAR did not report 'reached required accuracy'.",
            "Increase NSW/NELM, adjust ALGO/AMIX, or inspect the geometry before trusting energies.",
            mode=run_mode,
            calc_dir=str(cdir),
            converged=False,
            final_energy_ev=None,
            last_raw_energy_ev=summary["final_energy_ev"],
        )

    opt_cif = None
    contcar = cdir / "CONTCAR"
    if contcar.is_file() and contcar.stat().st_size > 0:
        atoms = read(str(contcar))
        target = ensure_parent_dir(output_cif or (cdir / "optimized_structure.cif"))
        write(str(target), atoms)
        opt_cif = str(target)

    return ok_response(
        f"Parsed converged VASP result: E={summary['final_energy_ev']:.6f} eV.",
        mode=run_mode,
        calc_dir=str(cdir),
        converged=True,
        final_energy_ev=summary["final_energy_ev"],
        fermi_energy_ev=summary["fermi_energy_ev"],
        n_ionic_steps=summary["n_ionic_steps"],
        optimized_structure=opt_cif,
        output_file=str(outcar),
    )


def vasp_structure_optimization(
    structure_path: str,
    calculation_dir: str = "work/vasp_opt",
    system_type: str = "bulk",
    encut: float = 520.0,
    ediff: float = 1e-6,
    kpoints_mesh: Optional[List[int]] = None,
    ismear: int = 0,
    sigma: float = 0.05,
    nsw: int = 100,
    ibrion: int = 2,
    isif: Optional[int] = None,
    mode: Optional[str] = None,
) -> Dict[str, Any]:
    """High-level VASP structure optimization wrapper (defaults ISIF safely by system_type)."""
    run_mode = _active_mode(mode)
    effective_isif = isif if isif is not None else (2 if system_type in ("slab", "molecule") else 3)
    calc_root = Path(calculation_dir)
    calc_id = calc_root.name or "vasp_opt"
    work_dir = str(calc_root.parent if str(calc_root.parent) not in ("", ".") else "work")

    sub = vasp_submit_job(
        structure_path=structure_path,
        calculation_type="relaxation",
        system_type=system_type,
        calculation_id=calc_id,
        work_dir=work_dir,
        encut=encut,
        ediff=ediff,
        kpoints_mesh=kpoints_mesh,
        ismear=ismear,
        sigma=sigma,
        nsw=nsw,
        ibrion=ibrion,
        isif=effective_isif,
        mode=run_mode,
    )
    if sub["status"] != "submitted":
        return sub

    if run_mode == "real":
        return sub

    # In mock/replay mode, complete check -> parse immediately
    def _finish() -> Dict[str, Any]:
        return vasp_parse_results(
            sub["calc_dir"],
            output_cif=str(calc_root / "optimized_structure.cif"),
            mode=run_mode,
        )

    if run_mode == "replay":
        cache = ReplayCache()
        return cache.execute(
            "vasp_structure_optimization",
            {"structure_path": structure_path, "system_type": system_type, "encut": encut, "isif": effective_isif},
            _finish,
            mode="replay",
        )
    return _finish()


def vasp_scf_calculation(
    structure_path: str,
    calculation_dir: str = "work/vasp_scf",
    system_type: str = "bulk",
    encut: float = 520.0,
    ediff: float = 1e-6,
    kpoints_mesh: Optional[List[int]] = None,
    ismear: int = 0,
    sigma: float = 0.05,
    mode: Optional[str] = None,
) -> Dict[str, Any]:
    """High-level VASP static SCF calculation (dual-mode)."""
    run_mode = _active_mode(mode)
    calc_root = Path(calculation_dir)
    sub = vasp_submit_job(
        structure_path=structure_path,
        calculation_type="scf",
        system_type=system_type,
        calculation_id=calc_root.name or "vasp_scf",
        work_dir=str(calc_root.parent if str(calc_root.parent) not in ("", ".") else "work"),
        encut=encut,
        ediff=ediff,
        kpoints_mesh=kpoints_mesh,
        ismear=ismear,
        sigma=sigma,
        nsw=0,
        ibrion=-1,
        isif=2,
        mode=run_mode,
    )
    if sub["status"] != "submitted" or run_mode == "real":
        return sub
    return vasp_parse_results(sub["calc_dir"], mode=run_mode)


def vasp_aimd_simulation(
    structure_path: str,
    calculation_dir: str = "work/vasp_aimd",
    temperature: float = 300.0,
    time_step_fs: float = 1.0,
    nsw: int = 500,
    system_type: str = "bulk",
    mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Submit or mock a VASP ab initio molecular dynamics (AIMD) simulation."""
    run_mode = _active_mode(mode)
    if temperature <= 0 or time_step_fs <= 0 or nsw < 1:
        return invalid_input_response(
            "INVALID_AIMD_PARAMS",
            "temperature, time_step_fs, and nsw must be positive.",
            "Example: temperature=300, time_step_fs=1.0, nsw=500.",
            mode=run_mode,
        )
    calc_root = Path(calculation_dir)
    sub = vasp_submit_job(
        structure_path=structure_path,
        calculation_type="aimd",
        system_type=system_type,
        calculation_id=calc_root.name or "vasp_aimd",
        work_dir=str(calc_root.parent if str(calc_root.parent) not in ("", ".") else "work"),
        nsw=nsw,
        ibrion=0,
        isif=2,
        extra_incar={"TEBEG": temperature, "TEEND": temperature, "POTIM": time_step_fs, "SMASS": 0},
        mode=run_mode,
    )
    if sub["status"] != "submitted" or run_mode == "real":
        return sub
    res = vasp_parse_results(sub["calc_dir"], mode=run_mode)
    if res["status"] == "ok":
        res["total_time_ps"] = round(nsw * time_step_fs / 1000.0, 4)
        res["temperature_k"] = temperature
    return res


def vasp_dos_calculation(
    structure_path: str,
    calculation_dir: str = "work/vasp_dos",
    system_type: str = "bulk",
    encut: float = 520.0,
    kpoints_mesh: Optional[List[int]] = None,
    mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Submit or mock a VASP Density of States (DOS) calculation."""
    run_mode = _active_mode(mode)
    calc_root = Path(calculation_dir)
    sub = vasp_submit_job(
        structure_path=structure_path,
        calculation_type="dos",
        system_type=system_type,
        calculation_id=calc_root.name or "vasp_dos",
        work_dir=str(calc_root.parent if str(calc_root.parent) not in ("", ".") else "work"),
        encut=encut,
        kpoints_mesh=kpoints_mesh,
        ismear=-5 if system_type == "bulk" else 0,
        extra_incar={"LORBIT": 11, "NEDOS": 2001},
        mode=run_mode,
    )
    if sub["status"] != "submitted" or run_mode == "real":
        return sub

    # Mock DOS summary
    res = vasp_parse_results(sub["calc_dir"], mode=run_mode)
    if res["status"] == "ok":
        dos_file = ensure_parent_dir(Path(sub["calc_dir"]) / "dos_summary.json")
        dos_payload = {
            "fermi_energy_ev": res["fermi_energy_ev"],
            "band_gap_ev": 0.0 if system_type == "slab" else 1.85,
            "d_band_center_ev": -2.14,
            "mode": run_mode,
        }
        dos_file.write_text(json.dumps(dos_payload, indent=2), encoding="utf-8")
        res.update(dos_payload)
        res["dos_file"] = str(dos_file)
    return res


def extract_work_function(
    structure_path: str,
    calculation_dir: str = "work/vasp_wf",
    locpot_path: Optional[str] = None,
    fermi_energy_ev: Optional[float] = None,
    plot_file: str = "work/work_function.png",
    mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute surface work function Phi = V_vacuum - E_F (dual-mode)."""
    run_mode = _active_mode(mode)
    path = resolve_existing_file(structure_path)
    if path is None:
        return invalid_input_response(
            "FILE_NOT_FOUND",
            f"Slab structure file not found: {structure_path}",
            "Provide an existing slab CIF/POSCAR path.",
            mode=run_mode,
        )
    atoms = read(str(path))
    z_max = float(atoms.cell.lengths()[2])

    if run_mode == "real" and locpot_path:
        try:
            from pymatgen.io.vasp import Locpot
        except ImportError as exc:
            return error_response(
                "MISSING_OPTIONAL_DEPENDENCY",
                f"Real LOCPOT parsing requires pymatgen: {exc}",
                mode=run_mode,
                fix_hint="Install `chem-cal-agent[vasp]` or use mock mode.",
            )
        lp = Locpot.from_file(locpot_path)
        profile = lp.get_average_along_axis(2)
        z_grid = np.linspace(0.0, z_max, len(profile))
        vacuum_ev = float(np.max(profile))
        ef_ev = float(fermi_energy_ev if fermi_energy_ev is not None else 0.0)
    else:
        z_grid = np.linspace(0.0, z_max, 200)
        center = 0.5 * z_max
        profile = 3.85 - 12.0 * np.exp(-((z_grid - center) ** 2) / (2.0 * (1.8 ** 2)))
        vacuum_ev = float(np.max(profile))
        ef_ev = float(fermi_energy_ev if fermi_energy_ev is not None else -1.25)

    wf_ev = vacuum_ev - ef_ev
    p_out = ensure_parent_dir(plot_file)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(z_grid, profile, linewidth=1.8, label="Planar avg potential")
    ax.axhline(vacuum_ev, color="tab:red", linestyle="--", label=f"V_vac = {vacuum_ev:.2f} eV")
    ax.axhline(ef_ev, color="tab:green", linestyle=":", label=f"E_F = {ef_ev:.2f} eV")
    ax.set_xlabel("z (Å)")
    ax.set_ylabel("Electrostatic Potential (eV)")
    ax.set_title(f"Work Function Φ = {wf_ev:.2f} eV")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(p_out), dpi=150)
    plt.close(fig)

    return ok_response(
        f"Work function computed: Φ = {wf_ev:.4f} eV.",
        mode=run_mode,
        work_function_ev=round(wf_ev, 4),
        vacuum_level_ev=round(vacuum_ev, 4),
        fermi_energy_ev=round(ef_ev, 4),
        plot_file=str(p_out),
    )


def plot_work_functions(
    work_functions_ev: List[float],
    labels: List[str],
    output_file: str = "work/work_function_comparison.png",
    title: str = "Work Function Comparison",
) -> Dict[str, Any]:
    """Create a bar-chart comparison of work functions across candidate surfaces."""
    if not work_functions_ev or len(work_functions_ev) != len(labels):
        return invalid_input_response(
            "INVALID_PLOT_INPUT",
            "work_functions_ev and labels must be non-empty lists of equal length.",
            "Pass matching lists of surface labels and Φ values in eV.",
        )
    out = ensure_parent_dir(output_file)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    bars = ax.bar(labels, work_functions_ev, color="#3b82f6", alpha=0.85)
    for bar, val in zip(bars, work_functions_ev):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + 0.05, f"{val:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Work Function (eV)")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(out), dpi=150)
    plt.close(fig)
    return ok_response(f"Saved work-function comparison plot to {out}.", plot_file=str(out))


def calculate_adsorption_energy(
    e_complex: float,
    e_substrate: float,
    e_adsorbate: float,
    energy_units: str = "eV",
    e_substrate_cp: Optional[float] = None,
    e_adsorbate_cp: Optional[float] = None,
) -> Dict[str, Any]:
    """Deterministic adsorption energy calculator with unit conversion and optional BSSE CP correction.

    Formula: E_ads = E_complex - (E_substrate + E_adsorbate)
    Convention: negative values indicate exothermic / favorable adsorption.
    """
    u = energy_units.strip().lower()
    if u == "ev":
        to_ev = 1.0
    elif u == "ha":
        to_ev = HA_TO_EV
    elif u == "kj/mol":
        to_ev = 1.0 / EV_TO_KJ_MOL
    elif u == "kcal/mol":
        to_ev = 1.0 / EV_TO_KCAL_MOL
    else:
        return invalid_input_response(
            "INVALID_UNIT",
            f"Unsupported energy_units={energy_units!r}.",
            "Use 'eV', 'Ha', 'kJ/mol', or 'kcal/mol'.",
        )

    raw_ev = (e_complex - (e_substrate + e_adsorbate)) * to_ev
    res: Dict[str, Any] = {
        "sign_convention": "E_ads = E_complex - (E_substrate + E_adsorbate); negative = favorable",
        "e_ads_ev": round(raw_ev, 6),
        "e_ads_kcal_mol": round(raw_ev * EV_TO_KCAL_MOL, 4),
        "e_ads_kj_mol": round(raw_ev * EV_TO_KJ_MOL, 4),
        "e_ads_ha": round(raw_ev / HA_TO_EV, 8),
        "bsse_corrected": False,
    }
    if e_substrate_cp is not None and e_adsorbate_cp is not None:
        cp_ev = (e_complex - (e_substrate_cp + e_adsorbate_cp)) * to_ev
        bsse_ev = cp_ev - raw_ev
        res.update(
            {
                "bsse_corrected": True,
                "e_ads_cp_ev": round(cp_ev, 6),
                "e_ads_cp_kcal_mol": round(cp_ev * EV_TO_KCAL_MOL, 4),
                "bsse_correction_ev": round(bsse_ev, 6),
                "bsse_correction_kcal_mol": round(bsse_ev * EV_TO_KCAL_MOL, 4),
            }
        )
    return ok_response(
        f"Adsorption energy = {raw_ev:.4f} eV ({res['e_ads_kcal_mol']:.2f} kcal/mol).",
        **res,
    )
