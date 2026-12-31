"""Dual-mode atomistic simulation tools (DeePMD, phonons, MD, elasticity, NEB).

In `mock`/`replay` modes these tools run lightweight deterministic physics/geometry
placeholders without requiring `deepmd-kit` or `phonopy`. In `real` mode optional
HPC packages are imported lazily with clear installation hints if absent.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase.io import read, write

from ..config import get_config
from ..schemas import (
    ensure_parent_dir,
    error_response,
    invalid_input_response,
    ok_response,
    resolve_existing_file,
)


def _active_mode(mode_override: Optional[str] = None) -> str:
    return (mode_override or get_config().mode).strip().lower()


def optimize_crystal_structure(
    input_structure: str,
    model_path: str = "",
    head: str = "Omat24",
    force_tolerance: float = 0.01,
    max_iterations: int = 200,
    relax_cell: bool = True,
    output_file: str = "work/dp_optimized.cif",
    mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Optimize a crystal structure using a Deep Potential (DP) model (dual-mode)."""
    run_mode = _active_mode(mode)
    path = resolve_existing_file(input_structure)
    if path is None:
        return invalid_input_response(
            "FILE_NOT_FOUND",
            f"Input structure not found: {input_structure}",
            "Provide an existing CIF/POSCAR path.",
            mode=run_mode,
        )
    if run_mode == "real":
        from ..backends import deepmd_hpc

        return deepmd_hpc.run_dp_optimize_real(
            input_structure=str(path),
            model_path=model_path,
            head=head,
            force_tolerance=force_tolerance,
            max_iterations=max_iterations,
            relax_cell=relax_cell,
            output_file=output_file,
        )

    atoms = read(str(path))
    out = ensure_parent_dir(output_file)
    write(str(out), atoms)
    mock_energy = round(-4.25 * len(atoms), 6)
    return ok_response(
        f"[MOCK] DP structure optimization completed for {atoms.get_chemical_formula()}.",
        mode=run_mode,
        optimized_structure=str(out),
        final_energy_ev=mock_energy,
        max_force_ev_per_a=round(force_tolerance * 0.4, 5),
        head=head,
        relax_cell=relax_cell,
        converged=True,
    )


def calculate_phonon(
    cif_file: str,
    model_path: str = "",
    head: str = "Omat24",
    supercell_matrix: Optional[List[int]] = None,
    displacement_distance: float = 0.005,
    temperatures: Optional[List[float]] = None,
    plot_path: str = "work/phonon_band.png",
    mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Calculate phonon dispersion / thermal properties (dual-mode)."""
    run_mode = _active_mode(mode)
    path = resolve_existing_file(cif_file)
    if path is None:
        return invalid_input_response(
            "FILE_NOT_FOUND",
            f"Structure file not found: {cif_file}",
            "Provide an existing CIF/POSCAR path.",
            mode=run_mode,
        )
    sc = supercell_matrix or [2, 2, 2]
    if run_mode == "real":
        from ..backends import deepmd_hpc

        return deepmd_hpc.run_dp_phonon_real(
            cif_file=str(path),
            model_path=model_path,
            head=head,
            supercell_matrix=sc,
            displacement_distance=displacement_distance,
            temperatures=temperatures,
            plot_path=plot_path,
        )

    atoms = read(str(path))
    return ok_response(
        f"[MOCK] Phonon calculation completed for {atoms.get_chemical_formula()} with supercell {sc}.",
        mode=run_mode,
        formula=atoms.get_chemical_formula(),
        head=head,
        supercell_matrix=sc,
        displacement_distance_angstrom=displacement_distance,
        temperatures_k=temperatures or [300.0],
        has_imaginary_modes=False,
        max_frequency_thz=14.2,
        free_energy_300k_kj_mol=round(12.5 * len(atoms), 3),
    )


def run_molecular_dynamics(
    structure_path: str,
    model_path: str = "",
    head: str = "Omat24",
    stages: Optional[List[Dict[str, Any]]] = None,
    temperature_k: float = 300.0,
    steps: int = 100,
    timestep_fs: float = 1.0,
    ensemble: str = "NVT",
    save_interval_steps: int = 100,
    traj_prefix: str = "traj",
    trajectory_file: str = "work/md_traj.xyz",
    seed: int = 42,
    mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Run a classical/ML-potential molecular dynamics simulation (dual-mode).

    In `real` mode, executes the full multi-stage ASE MD pipeline (`NVT`, `NVT-NH`,
    `NVT-Berendsen`, `NVT-Andersen`, `NVT-Langevin`, `NPT-aniso`, `NPT-tri`, `NVE`)
    via the isolated `backends.deepmd_hpc` module.
    """
    run_mode = _active_mode(mode)
    path = resolve_existing_file(structure_path)
    if path is None:
        return invalid_input_response(
            "FILE_NOT_FOUND",
            f"Structure file not found: {structure_path}",
            "Provide an existing structure path.",
            mode=run_mode,
        )
    if stages is None and (temperature_k <= 0 or steps < 1 or timestep_fs <= 0):
        return invalid_input_response(
            "INVALID_MD_PARAMS",
            "temperature_k, steps, and timestep_fs must all be positive.",
            "Example: temperature_k=300.0, steps=100, timestep_fs=1.0.",
            mode=run_mode,
        )

    effective_stages = stages if stages else [
        {
            "mode": ensemble,
            "temperature_K": temperature_k,
            "runtime_ps": round(steps * timestep_fs / 1000.0, 6),
            "timestep_ps": round(timestep_fs / 1000.0, 6),
        }
    ]

    if run_mode == "real":
        from ..backends import deepmd_hpc

        return deepmd_hpc.run_dp_md_real(
            structure_path=str(path),
            model_path=model_path,
            stages=effective_stages,
            head=head,
            save_interval_steps=save_interval_steps,
            traj_prefix=traj_prefix,
            trajectory_file=trajectory_file,
            seed=seed,
        )

    atoms = read(str(path))
    # Generate a clean lightweight mock trajectory with tiny thermal displacements
    rng = np.random.default_rng(seed)
    frames = []
    n_frames = min(max(steps // 20, 5), 20)
    for _ in range(n_frames):
        snap = atoms.copy()
        snap.positions = snap.positions + rng.normal(0.0, 0.03, size=snap.positions.shape)
        frames.append(snap)
    out = ensure_parent_dir(trajectory_file)
    write(str(out), frames)
    return ok_response(
        f"[MOCK] {ensemble} MD finished ({len(effective_stages)} stage(s), {steps} steps at {temperature_k} K).",
        mode=run_mode,
        trajectory_file=str(out),
        n_frames=len(frames),
        n_stages=len(effective_stages),
        temperature_k=temperature_k,
        total_time_ps=round(sum(float(s.get("runtime_ps", 0.0)) for s in effective_stages), 4),
    )


def calculate_msd(
    trajectory_file: str,
    element: Optional[str] = None,
    timestep_fs: float = 1.0,
) -> Dict[str, Any]:
    """Compute Mean Squared Displacement (MSD) from an ASE-readable trajectory."""
    path = resolve_existing_file(trajectory_file)
    if path is None:
        return invalid_input_response(
            "FILE_NOT_FOUND",
            f"Trajectory file not found: {trajectory_file}",
            "Run run_molecular_dynamics first or pass a valid trajectory path.",
        )
    frames = read(str(path), index=":")
    if len(frames) < 2:
        return invalid_input_response(
            "TOO_FEW_FRAMES",
            f"Trajectory has only {len(frames)} frame(s); need at least 2.",
            "Provide a multi-frame trajectory file.",
        )

    if element:
        idx = [i for i, a in enumerate(frames[0]) if a.symbol == element]
        if not idx:
            return invalid_input_response(
                "ELEMENT_NOT_FOUND",
                f"Element '{element}' not present in trajectory.",
                f"Available elements: {sorted(set(frames[0].get_chemical_symbols()))}.",
            )
    else:
        idx = list(range(len(frames[0])))

    r0 = frames[0].positions[idx]
    msd_vals = [float(np.mean(np.sum((f.positions[idx] - r0) ** 2, axis=1))) for f in frames]
    times_ps = [round(i * timestep_fs / 1000.0, 6) for i in range(len(frames))]
    return ok_response(
        f"Computed MSD over {len(frames)} frames ({len(idx)} tracked atoms).",
        n_frames=len(frames),
        element=element or "all",
        times_ps=times_ps,
        msd_angstrom2=[round(v, 6) for v in msd_vals],
        final_msd_angstrom2=round(msd_vals[-1], 6),
    )


def analyze_hydrogen_bonds(
    structure_path: str,
    donor_acceptor_cutoff: float = 3.5,
    h_acceptor_cutoff: float = 2.5,
) -> Dict[str, Any]:
    """Identify candidate O-H...O / N-H...O hydrogen bonds from geometric cutoffs."""
    path = resolve_existing_file(structure_path)
    if path is None:
        return invalid_input_response(
            "FILE_NOT_FOUND",
            f"Structure file not found: {structure_path}",
            "Provide an existing CIF/XYZ structure path.",
        )
    atoms = read(str(path))
    symbols = atoms.get_chemical_symbols()
    dists = atoms.get_all_distances(mic=bool(atoms.pbc.any()))

    donors_acceptors = [i for i, s in enumerate(symbols) if s in ("O", "N", "F")]
    hydrogens = [i for i, s in enumerate(symbols) if s == "H"]

    hbonds: List[Dict[str, Any]] = []
    for h_idx in hydrogens:
        bonded = [d for d in donors_acceptors if 0.5 < dists[h_idx, d] <= 1.25]
        for d_idx in bonded:
            for a_idx in donors_acceptors:
                if a_idx == d_idx:
                    continue
                if dists[d_idx, a_idx] <= donor_acceptor_cutoff and dists[h_idx, a_idx] <= h_acceptor_cutoff:
                    hbonds.append(
                        {
                            "donor": f"{symbols[d_idx]}{d_idx}",
                            "hydrogen": f"H{h_idx}",
                            "acceptor": f"{symbols[a_idx]}{a_idx}",
                            "d_a_distance": round(float(dists[d_idx, a_idx]), 3),
                            "h_a_distance": round(float(dists[h_idx, a_idx]), 3),
                        }
                    )

    return ok_response(
        f"Found {len(hbonds)} candidate hydrogen bonds.",
        count=len(hbonds),
        hbonds=hbonds[:50],
    )


def calculate_rdf(
    structure_path: str,
    r_max: float = 6.0,
    n_bins: int = 60,
) -> Dict[str, Any]:
    """Compute the radial distribution function g(r) from a structure file."""
    path = resolve_existing_file(structure_path)
    if path is None:
        return invalid_input_response(
            "FILE_NOT_FOUND",
            f"Structure file not found: {structure_path}",
            "Provide an existing CIF/XYZ structure path.",
        )
    atoms = read(str(path))
    if len(atoms) < 2:
        return invalid_input_response(
            "TOO_FEW_ATOMS",
            "RDF requires at least 2 atoms.",
            "Provide a supercell or multi-atom structure.",
        )

    dists = atoms.get_all_distances(mic=bool(atoms.pbc.any()))
    tri = dists[np.triu_indices(len(atoms), k=1)]
    tri = tri[(tri > 1e-6) & (tri <= r_max)]
    hist, edges = np.histogram(tri, bins=n_bins, range=(0.0, r_max))
    radii = 0.5 * (edges[:-1] + edges[1:])
    dr = edges[1] - edges[0]
    vol = float(atoms.get_volume()) if atoms.pbc.any() and atoms.get_volume() > 0 else (4.0 / 3.0) * math.pi * (r_max ** 3)
    rho = len(atoms) / vol
    shell_vol = 4.0 * math.pi * (radii ** 2) * dr
    norm = np.where(shell_vol * rho * len(atoms) > 0, (2.0 * hist) / (shell_vol * rho * len(atoms)), 0.0)

    return ok_response(
        f"Computed RDF up to {r_max} A with {n_bins} bins.",
        r_angstrom=[round(float(x), 4) for x in radii],
        g_r=[round(float(y), 4) for y in norm],
        n_pairs=int(len(tri)),
    )


def plot_rdf(
    r_angstrom: List[float],
    g_r: List[float],
    output_file: str = "work/rdf.png",
    title: str = "Radial Distribution Function",
) -> Dict[str, Any]:
    """Plot g(r) vs r and save as PNG."""
    if not r_angstrom or len(r_angstrom) != len(g_r):
        return invalid_input_response(
            "INVALID_RDF_DATA",
            "r_angstrom and g_r must be non-empty lists of equal length.",
            "Pass the outputs directly from calculate_rdf.",
        )
    out = ensure_parent_dir(output_file)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(r_angstrom, g_r, linewidth=1.8)
    ax.set_xlabel("r (Å)")
    ax.set_ylabel("g(r)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(out), dpi=150)
    plt.close(fig)
    return ok_response(f"Saved RDF plot to {out}.", plot_file=str(out))


def calculate_elastic_constants(
    structure_path: str,
    model_path: str = "",
    head: str = "Omat24",
    norm_strains: Optional[List[float]] = None,
    norm_shear_strains: Optional[List[float]] = None,
    mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute bulk/shear moduli and elastic tensor summary (dual-mode)."""
    run_mode = _active_mode(mode)
    path = resolve_existing_file(structure_path)
    if path is None:
        return invalid_input_response(
            "FILE_NOT_FOUND",
            f"Structure file not found: {structure_path}",
            "Provide an existing crystal structure path.",
            mode=run_mode,
        )
    if run_mode == "real":
        from ..backends import deepmd_hpc

        return deepmd_hpc.run_dp_elastic_real(
            structure_path=str(path),
            model_path=model_path,
            head=head,
            norm_strains=norm_strains,
            norm_shear_strains=norm_shear_strains,
        )

    atoms = read(str(path))
    return ok_response(
        f"[MOCK] Elastic properties estimated for {atoms.get_chemical_formula()}.",
        mode=run_mode,
        formula=atoms.get_chemical_formula(),
        head=head,
        bulk_modulus_gpa=82.5,
        shear_modulus_gpa=39.2,
        youngs_modulus_gpa=101.6,
        poissons_ratio=0.295,
    )


def run_neb(
    initial_structure: str,
    final_structure: str,
    n_images: int = 5,
    model_path: str = "",
    head: str = "Omat24",
    max_force: float = 0.05,
    max_steps: int = 500,
    output_label: str = "work/neb_band",
    mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Run Nudged Elastic Band (NEB) transition-state barrier estimation (dual-mode)."""
    run_mode = _active_mode(mode)
    if resolve_existing_file(initial_structure) is None or resolve_existing_file(final_structure) is None:
        return invalid_input_response(
            "FILE_NOT_FOUND",
            "Both initial_structure and final_structure must exist.",
            "Check file paths and retry.",
            mode=run_mode,
        )
    if n_images < 3:
        return invalid_input_response(
            "INVALID_N_IMAGES",
            f"n_images must be >= 3, got {n_images}.",
            "Use 5 or 7 intermediate images.",
            mode=run_mode,
        )
    if run_mode == "real":
        from ..backends import deepmd_hpc

        return deepmd_hpc.run_dp_neb_real(
            initial_structure=initial_structure,
            final_structure=final_structure,
            model_path=model_path,
            head=head,
            n_images=n_images,
            max_force=max_force,
            max_steps=max_steps,
            output_label=output_label,
        )

    # Smooth symmetric-like mock barrier profile
    xs = np.linspace(0.0, 1.0, n_images + 2)
    energies = [round(float(0.68 * math.sin(math.pi * x) ** 2), 4) for x in xs]
    return ok_response(
        f"[MOCK] NEB pathway computed ({n_images} intermediate images).",
        mode=run_mode,
        head=head,
        n_images=n_images,
        relative_energies_ev=energies,
        activation_barrier_ev=max(energies),
    )
