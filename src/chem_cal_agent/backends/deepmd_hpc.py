"""Full real-mode HPC implementations for DeepMD, Phonopy, multi-stage MD, Elastic, and NEB.

All heavy dependencies (`deepmd-kit`, `phonopy`, `pymatgen`) are imported lazily inside
each function so this module itself can always be imported safely without conflict.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from ase import Atoms, units
from ase.io import read, write

from ..schemas import (
    EV_A3_TO_GPA,
    THZ_TO_K,
    ensure_parent_dir,
    error_response,
    invalid_input_response,
    ok_response,
    resolve_existing_file,
)


def _require_model_path(model_path: str) -> Optional[Dict[str, Any]]:
    if not model_path:
        return invalid_input_response(
            "MODEL_PATH_REQUIRED",
            "model_path is required when running Deep Potential workflows in real mode.",
            "Pass a local path to a .pb or .pth Deep Potential model file.",
            mode="real",
        )
    if not resolve_existing_file(model_path) and not model_path.startswith(("http://", "https://")):
        return invalid_input_response(
            "MODEL_NOT_FOUND",
            f"Deep Potential model file not found: {model_path!r}",
            "Verify the model file path on the compute node.",
            mode="real",
        )
    return None


def _build_dp_calculator(model_path: str, head: str = "Omat24") -> Any:
    from deepmd.calculator import DP  # type: ignore[import-not-found]

    if head:
        try:
            return DP(model=str(model_path), head=head)
        except TypeError:
            # Older DP models/versions may not accept the `head` keyword
            return DP(model=str(model_path))
    return DP(model=str(model_path))


def run_dp_optimize_real(
    input_structure: str,
    model_path: str,
    head: str = "Omat24",
    force_tolerance: float = 0.01,
    max_iterations: int = 200,
    relax_cell: bool = True,
    output_file: str = "work/dp_optimized.cif",
    traj_file: Optional[str] = None,
) -> Dict[str, Any]:
    """Optimize crystal geometry (and optionally cell) using a Deep Potential model."""
    m_err = _require_model_path(model_path)
    if m_err:
        return m_err
    try:
        from ase.constraints import ExpCellFilter
        from ase.optimize import BFGS

        calc = _build_dp_calculator(model_path, head=head)
    except ImportError as exc:
        return error_response(
            "MISSING_OPTIONAL_DEPENDENCY",
            f"Real DP optimization requires deepmd-kit: {exc}",
            mode="real",
            fix_hint="Install with: pip install 'chem-cal-agent[deepmd]'",
        )

    try:
        atoms = read(str(input_structure))
        atoms.calc = calc
        out = ensure_parent_dir(output_file)
        traj_path = ensure_parent_dir(traj_file or str(out.with_name(out.stem + "_traj.extxyz")))
        if traj_path.exists():
            traj_path.unlink()

        target = ExpCellFilter(atoms) if relax_cell else atoms
        optimizer = BFGS(target, trajectory=str(traj_path))
        converged = bool(optimizer.run(fmax=force_tolerance, steps=max_iterations))
        write(str(out), atoms)
        final_energy = float(atoms.get_potential_energy())
        return ok_response(
            f"DP optimization finished in {optimizer.nsteps} steps (converged={converged}).",
            mode="real",
            optimized_structure=str(out),
            optimization_traj=str(traj_path),
            final_energy_ev=round(final_energy, 6),
            n_steps=int(optimizer.nsteps),
            relax_cell=relax_cell,
            converged=converged,
        )
    except Exception as exc:
        logging.error("DP optimization failed: %s", exc, exc_info=True)
        return error_response("DP_OPTIMIZATION_FAILED", str(exc), mode="real")


def run_dp_phonon_real(
    cif_file: str,
    model_path: str,
    head: str = "Omat24",
    supercell_matrix: Optional[List[int]] = None,
    displacement_distance: float = 0.005,
    temperatures: Optional[List[float]] = None,
    plot_path: str = "work/phonon_band.png",
) -> Dict[str, Any]:
    """Calculate phonon dispersion and thermal properties via Phonopy + Deep Potential."""
    m_err = _require_model_path(model_path)
    if m_err:
        return m_err
    try:
        from phonopy import Phonopy  # type: ignore[import-not-found]
        from phonopy.harmonic.dynmat_to_fc import get_commensurate_points  # type: ignore[import-not-found]
        from phonopy.structure.atoms import PhonopyAtoms  # type: ignore[import-not-found]

        dp_calc = _build_dp_calculator(model_path, head=head)
    except ImportError as exc:
        return error_response(
            "MISSING_OPTIONAL_DEPENDENCY",
            f"Real phonon calculation requires phonopy and deepmd-kit: {exc}",
            mode="real",
            fix_hint="Install with: pip install 'chem-cal-agent[deepmd]'",
        )

    sc_mat = supercell_matrix if supercell_matrix else [2, 2, 2]
    temps = temperatures if temperatures else [300.0]

    try:
        atoms = read(str(cif_file))
        ph_atoms = PhonopyAtoms(
            symbols=atoms.get_chemical_symbols(),
            cell=atoms.get_cell(),
            scaled_positions=atoms.get_scaled_positions(),
        )
        phonon = Phonopy(ph_atoms, sc_mat)
        phonon.generate_displacements(distance=displacement_distance)

        force_sets = []
        for sc in phonon.supercells_with_displacements:
            sc_atoms = Atoms(
                cell=sc.cell,
                symbols=sc.symbols,
                scaled_positions=sc.scaled_positions,
                pbc=True,
            )
            sc_atoms.calc = dp_calc
            force = sc_atoms.get_forces()
            force_sets.append(force - np.mean(force, axis=0))

        phonon.forces = force_sets
        phonon.produce_force_constants()

        phonon.run_mesh([10, 10, 10])
        phonon.run_thermal_properties(temperatures=temps)
        thermal = phonon.get_thermal_properties_dict()

        comm_q = get_commensurate_points(phonon.supercell_matrix)
        freqs = np.array([phonon.get_frequencies(q) for q in comm_q])
        max_freq_thz = float(np.max(freqs))
        min_freq_thz = float(np.min(freqs))

        plot_out = ensure_parent_dir(plot_path)
        band_yaml_path = plot_out.with_name(plot_out.stem + "_band.yaml")
        phonon.auto_band_structure(
            npoints=101,
            write_yaml=True,
            filename=str(band_yaml_path),
        )
        plot = phonon.plot_band_structure()
        plot.savefig(str(plot_out), dpi=300)

        return ok_response(
            f"Phonon calculation completed for {atoms.get_chemical_formula()}.",
            mode="real",
            formula=atoms.get_chemical_formula(),
            supercell_matrix=sc_mat,
            temperatures_k=[float(t) for t in temps],
            entropy_j_mol_k=float(thermal["entropy"][0]),
            free_energy_kj_mol=float(thermal["free_energy"][0]),
            heat_capacity_j_mol_k=float(thermal["heat_capacity"][0]),
            max_frequency_thz=round(max_freq_thz, 4),
            max_frequency_k=round(max_freq_thz * THZ_TO_K, 3),
            has_imaginary_modes=bool(min_freq_thz < -0.1),
            band_plot=str(plot_out),
            band_yaml=str(band_yaml_path),
        )
    except Exception as exc:
        logging.error("Phonon calculation failed: %s", exc, exc_info=True)
        return error_response("PHONON_CALC_FAILED", str(exc), mode="real")


def _log_md_progress(atoms: Atoms, dyn: Any) -> None:
    epot = atoms.get_potential_energy()
    ekin = atoms.get_kinetic_energy()
    temp = ekin / (1.5 * len(atoms) * units.kB)
    logging.info("Step: %6d, E_pot: %.3f eV, T: %.2f K", dyn.nsteps, epot, temp)


def _run_md_stage(
    atoms: Atoms,
    stage: Dict[str, Any],
    save_interval_steps: int,
    traj_file: Path,
    seed: int,
    stage_id: int,
) -> Atoms:
    from ase.md.andersen import Andersen
    from ase.md.langevin import Langevin
    from ase.md.nose_hoover_chain import NoseHooverChainNVT
    from ase.md.npt import NPT
    from ase.md.nvtberendsen import NVTBerendsen
    from ase.md.velocitydistribution import (
        MaxwellBoltzmannDistribution,
        Stationary,
        ZeroRotation,
    )
    from ase.md.verlet import VelocityVerlet

    temperature_k = stage.get("temperature_K", stage.get("temperature_k"))
    pressure = stage.get("pressure")
    ensemble = str(stage["mode"])
    runtime_ps = float(stage["runtime_ps"])
    # Support both legacy (`timestep`, `tau_t`, `tau_p`) and explicit `*_ps` keys
    timestep_ps = float(stage.get("timestep_ps", stage.get("timestep", 0.0005)))
    tau_t_ps = float(stage.get("tau_t_ps", stage.get("tau_t", 0.01)))
    tau_p_ps = float(stage.get("tau_p_ps", stage.get("tau_p", 0.1)))

    timestep_fs = timestep_ps * 1000.0
    total_steps = max(1, int(round(runtime_ps * 1000.0 / timestep_fs)))

    if stage_id == 1 and temperature_k is not None:
        MaxwellBoltzmannDistribution(
            atoms,
            temperature_K=float(temperature_k),
            rng=np.random.RandomState(seed),
        )
        Stationary(atoms)
        ZeroRotation(atoms)

    if ensemble in ("NVT", "NVT-NH"):
        dyn: Any = NoseHooverChainNVT(
            atoms,
            timestep=timestep_fs * units.fs,
            temperature_K=float(temperature_k),
            tdamp=tau_t_ps * 1000.0 * units.fs,
        )
    elif ensemble == "NVT-Berendsen":
        dyn = NVTBerendsen(
            atoms,
            timestep=timestep_fs * units.fs,
            temperature_K=float(temperature_k),
            taut=tau_t_ps * 1000.0 * units.fs,
        )
    elif ensemble == "NVT-Andersen":
        dyn = Andersen(
            atoms,
            timestep=timestep_fs * units.fs,
            temperature_K=float(temperature_k),
            friction=1.0 / (tau_t_ps * 1000.0 * units.fs),
            rng=np.random.RandomState(seed),
        )
    elif ensemble in ("NVT-Langevin", "Langevin"):
        dyn = Langevin(
            atoms,
            timestep=timestep_fs * units.fs,
            temperature_K=float(temperature_k),
            friction=1.0 / (tau_t_ps * 1000.0 * units.fs),
            rng=np.random.RandomState(seed),
        )
    elif ensemble in ("NPT-aniso", "NPT-tri"):
        if pressure is None:
            raise ValueError(f"Pressure (GPa) must be specified for {ensemble} stage.")
        mask = np.eye(3, dtype=bool) if ensemble == "NPT-aniso" else None
        dyn = NPT(
            atoms,
            timestep=timestep_fs * units.fs,
            temperature_K=float(temperature_k),
            externalstress=float(pressure) * units.GPa,
            ttime=tau_t_ps * 1000.0 * units.fs,
            pfactor=tau_p_ps * 1000.0 * units.fs,
            mask=mask,
        )
    elif ensemble == "NVE":
        dyn = VelocityVerlet(atoms, timestep=timestep_fs * units.fs)
    else:
        raise ValueError(
            f"Unsupported MD ensemble mode={ensemble!r}. "
            "Use NVT, NVT-NH, NVT-Berendsen, NVT-Andersen, NVT-Langevin, NPT-aniso, NPT-tri, or NVE."
        )

    ensure_parent_dir(traj_file)
    if traj_file.exists():
        traj_file.unlink()

    def _write_frame() -> None:
        results = getattr(atoms.calc, "results", {}) if atoms.calc is not None else {}
        energy = results.get("energy", atoms.get_potential_energy())
        forces = results.get("forces", atoms.get_forces())
        stress = results.get("stress", atoms.get_stress(voigt=False))

        if np.isnan(energy).any() or np.isnan(forces).any() or np.isnan(stress).any():
            raise ValueError("NaN detected in MD simulation outputs. Aborting trajectory write.")

        snap = atoms.copy()
        snap.info["energy"] = float(energy)
        snap.arrays["force"] = np.array(forces)
        snap.info["virial"] = -np.array(stress) * atoms.get_volume()
        write(str(traj_file), snap, format="extxyz", append=True)

    dyn.attach(_write_frame, interval=max(1, save_interval_steps))
    dyn.attach(lambda: _log_md_progress(atoms, dyn), interval=100)
    dyn.run(total_steps)
    return atoms


def run_dp_md_real(
    structure_path: str,
    model_path: str,
    stages: List[Dict[str, Any]],
    head: str = "Omat24",
    save_interval_steps: int = 100,
    traj_prefix: str = "traj",
    trajectory_file: str = "work/md_traj.extxyz",
    seed: int = 42,
) -> Dict[str, Any]:
    """Run a multi-stage MD simulation pipeline (NVT/NPT/NVE) with a Deep Potential model."""
    m_err = _require_model_path(model_path)
    if m_err:
        return m_err
    try:
        calc = _build_dp_calculator(model_path, head=head)
    except ImportError as exc:
        return error_response(
            "MISSING_OPTIONAL_DEPENDENCY",
            f"Real DP molecular dynamics requires deepmd-kit: {exc}",
            mode="real",
            fix_hint="Install with: pip install 'chem-cal-agent[deepmd]'",
        )

    try:
        atoms = read(str(structure_path))
        atoms.calc = calc
        traj_base = Path(trajectory_file)
        traj_dir = traj_base.parent / "trajs_files"
        traj_dir.mkdir(parents=True, exist_ok=True)
        stage_trajs: List[str] = []

        for idx, stage in enumerate(stages, start=1):
            st_file = traj_dir / f"{traj_prefix}_stage{idx}_{stage['mode']}.extxyz"
            atoms = _run_md_stage(
                atoms=atoms,
                stage=stage,
                save_interval_steps=save_interval_steps,
                traj_file=st_file,
                seed=seed,
                stage_id=idx,
            )
            stage_trajs.append(str(st_file))

        final_struct = ensure_parent_dir(traj_base.parent / f"{traj_prefix}_final.xyz")
        write(str(final_struct), atoms)
        return ok_response(
            f"Multi-stage MD pipeline completed ({len(stages)} stage(s)).",
            mode="real",
            final_structure=str(final_struct),
            trajectory_file=stage_trajs[-1] if stage_trajs else str(traj_base),
            stage_trajectories=stage_trajs,
            trajectory_dir=str(traj_dir),
            n_stages=len(stages),
        )
    except Exception as exc:
        logging.error("MD pipeline failed: %s", exc, exc_info=True)
        return error_response("MD_CALC_FAILED", str(exc), mode="real")


def _fit_elastic_tensor_from_strains(
    strains: List[Any],
    stresses: List[Any],
    eq_stress: Optional[Any] = None,
    tol: float = 1e-10,
) -> Any:
    from pymatgen.analysis.elasticity import ElasticTensor  # type: ignore[import-not-found]
    from pymatgen.analysis.elasticity.elastic import get_strain_state_dict  # type: ignore[import-not-found]

    strain_states = [tuple(ss) for ss in np.eye(6)]
    ss_dict = get_strain_state_dict(
        strains,
        stresses,
        eq_stress=eq_stress,
        add_eq=eq_stress is not None,
    )
    c_ij = np.zeros((6, 6))
    for ii in range(6):
        strain = ss_dict[strain_states[ii]]["strains"]
        stress = ss_dict[strain_states[ii]]["stresses"]
        for jj in range(6):
            fit = np.polyfit(strain[:, ii], stress[:, jj], 1, full=True)
            c_ij[ii, jj] = fit[0][0]
    return ElasticTensor.from_voigt(c_ij).zeroed(tol)


def run_dp_elastic_real(
    structure_path: str,
    model_path: str,
    head: str = "Omat24",
    norm_strains: Optional[List[float]] = None,
    norm_shear_strains: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """Calculate elastic moduli via DeformedStructureSet + ElasticTensor + Deep Potential."""
    m_err = _require_model_path(model_path)
    if m_err:
        return m_err
    try:
        from pymatgen.analysis.elasticity import DeformedStructureSet, Strain  # type: ignore[import-not-found]
        from pymatgen.io.ase import AseAtomsAdaptor  # type: ignore[import-not-found]

        calc = _build_dp_calculator(model_path, head=head)
    except ImportError as exc:
        return error_response(
            "MISSING_OPTIONAL_DEPENDENCY",
            f"Real elastic constant calculation requires pymatgen and deepmd-kit: {exc}",
            mode="real",
            fix_hint="Install with: pip install 'chem-cal-agent[vasp,deepmd]'",
        )

    n_strains = norm_strains if norm_strains is not None else np.linspace(-0.01, 0.01, 4).tolist()
    s_strains = norm_shear_strains if norm_shear_strains is not None else np.linspace(-0.06, 0.06, 4).tolist()

    try:
        relaxed_atoms = read(str(structure_path))
        structure = AseAtomsAdaptor.get_structure(relaxed_atoms)
        deformed_set = DeformedStructureSet(structure, n_strains, s_strains)

        stresses = []
        for dstruct in deformed_set:
            atoms = dstruct.to_ase_atoms()
            atoms.calc = calc
            stresses.append(atoms.get_stress(voigt=False))

        strains = [Strain.from_deformation(defm) for defm in deformed_set.deformations]
        relaxed_atoms.calc = calc
        eq_stress = relaxed_atoms.get_stress(voigt=False)

        et = _fit_elastic_tensor_from_strains(strains=strains, stresses=stresses, eq_stress=eq_stress)
        k_gpa = float(et.k_vrh * EV_A3_TO_GPA)
        g_gpa = float(et.g_vrh * EV_A3_TO_GPA)
        e_gpa = float(9.0 * k_gpa * g_gpa / (3.0 * k_gpa + g_gpa)) if (3.0 * k_gpa + g_gpa) != 0 else 0.0
        nu = float((3.0 * k_gpa - 2.0 * g_gpa) / (2.0 * (3.0 * k_gpa + g_gpa))) if (3.0 * k_gpa + g_gpa) != 0 else 0.0

        return ok_response(
            f"Elastic constants computed for {relaxed_atoms.get_chemical_formula()}.",
            mode="real",
            formula=relaxed_atoms.get_chemical_formula(),
            bulk_modulus_gpa=round(k_gpa, 4),
            shear_modulus_gpa=round(g_gpa, 4),
            youngs_modulus_gpa=round(e_gpa, 4),
            poissons_ratio=round(nu, 4),
        )
    except Exception as exc:
        logging.error("Elastic constant calculation failed: %s", exc, exc_info=True)
        return error_response("ELASTIC_CALC_FAILED", str(exc), mode="real")


def run_dp_neb_real(
    initial_structure: str,
    final_structure: str,
    model_path: str,
    head: str = "Omat24",
    n_images: int = 5,
    max_force: float = 0.05,
    max_steps: int = 500,
    output_label: str = "work/neb_band",
) -> Dict[str, Any]:
    """Run two-stage (standard -> climbing-image) IDPP NEB using a Deep Potential model."""
    m_err = _require_model_path(model_path)
    if m_err:
        return m_err
    try:
        from ase.mep import NEB, NEBTools
        from ase.optimize import BFGS

        calc = _build_dp_calculator(model_path, head=head)
    except ImportError as exc:
        return error_response(
            "MISSING_OPTIONAL_DEPENDENCY",
            f"Real NEB calculation requires deepmd-kit: {exc}",
            mode="real",
            fix_hint="Install with: pip install 'chem-cal-agent[deepmd]'",
        )

    try:
        initial_atoms = read(str(initial_structure))
        final_atoms = read(str(final_structure))
        images = [initial_atoms] + [initial_atoms.copy() for _ in range(n_images)] + [final_atoms]
        for img in images:
            img.calc = calc

        neb = NEB(images, climb=False, allow_shared_calculator=True)
        neb.interpolate(method="idpp")

        opt = BFGS(neb)
        conv_init = bool(opt.run(fmax=0.45, steps=min(200, max_steps)))
        conv_final = conv_init
        if conv_init:
            neb.climb = True
            conv_final = bool(opt.run(fmax=max_force, steps=max_steps))

        neb_tool = NEBTools(neb.images)
        barrier, delta_e = neb_tool.get_barrier()
        out_label_path = ensure_parent_dir(output_label)
        neb_tool.plot_bands(label=str(out_label_path))
        return ok_response(
            f"NEB calculation completed (barrier={float(barrier):.4f} eV, converged={conv_final}).",
            mode="real",
            n_images=n_images,
            activation_barrier_ev=round(float(barrier), 6),
            reaction_energy_ev=round(float(delta_e), 6),
            converged=conv_final,
            neb_plot=f"{out_label_path}.pdf",
        )
    except Exception as exc:
        logging.error("NEB calculation failed: %s", exc, exc_info=True)
        return error_response("NEB_CALC_FAILED", str(exc), mode="real")
