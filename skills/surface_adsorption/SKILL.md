---
name: surface-adsorption
description: Build a periodic surface slab, place an adsorbate, validate safe VASP parameters, run async optimization/SCF (mock or real SLURM), and compute adsorption energy and work function.
---

# Surface Adsorption & Work Function Skill

## 1. Scope & Guardrails
- **Supported**: Periodic bulk crystals and surface slabs (default demo crystal: pure $\beta\text{-Ni(OH)}_2$).
- **Hard Guardrail**: Surface slabs **MUST** use `ISIF=2` (fixed cell/vacuum) and `kz=1` in `KPOINTS`. Submitting `ISIF=3` on a `slab` is deterministically rejected with `UNSAFE_SLAB_ISIF`.
- **Execution Modes**: `mock` (offline deterministic run), `replay` (cached regression), `real` (SLURM + VASP).

## 2. Standard Workflow (SOP)
1. **Build Supercell / Slab**: `make_supercell_structure` → `build_surface_slab(layers=..., vacuum=15.0)`
2. **Build & Place Adsorbate**: `build_molecule_structure` → `build_surface_adsorbate(shift=None | [x, y], height=2.0)`
3. **Parameter Recommendation**: `recommend_calculation_parameters(system_type="slab", calculation_type="optimization")`
4. **Async Calculation Lifecycle**:
   - `vasp_submit_job(..., system_type="slab", isif=2)` → `job_id`, `calc_dir`
   - `vasp_check_job_status(calc_dir)` → wait until `COMPLETED`
   - `vasp_parse_results(calc_dir)` → verify `status == "ok"` and `converged == True`
5. **Deterministic Post-processing**:
   - `calculate_adsorption_energy(e_complex, e_substrate, e_adsorbate, energy_units="eV")`
   - `extract_work_function(slab_path, fermi_energy_ev=...)`

## 3. Acceptance Criteria
- Every calculation step reports `status == "ok"` and `converged == True`.
- Unconverged or corrupted `OUTCAR` files return `status == "failed_convergence"` and `final_energy_ev = null` (never `0.0`).
- Final answer explicitly states `ENCUT`, `kpoints_mesh`, `ISIF`, units, and the adsorption energy sign convention (`negative = exothermic/favorable`).

## 4. Failure Taxonomy & Recovery
| Category | Symptom | Action |
| :--- | :--- | :--- |
| Tool Error | `OUTCAR_NOT_FOUND` or `SLURM_SCRIPT_MISSING` | Check `calc_dir` path consistency and `submit.sh`. |
| Parameter Error | `UNSAFE_SLAB_ISIF`, `UNSAFE_SLAB_KPOINTS`, `ATOM_OVERLAP` | Fix using the returned `fix_hint` before resubmitting. |
| Convergence Error | `VASP_NOT_CONVERGED` | Stop reporting energy; adjust `NSW`/`NELM`/`ALGO` or geometry. |
| Expression Error | Wrong sign or LLM-computed unit conversion | Always delegate arithmetic to `calculate_adsorption_energy`. |
