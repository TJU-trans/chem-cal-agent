---
name: structure-defect
description: Construct doped or vacant crystal/surface structures and compute defect formation energies and equilibrium Boltzmann concentrations with full index and chemical-potential validation.
---

# Structure Defect & Doping Skill

## 1. Scope & Inputs
- Input structure file (`CIF`, `POSCAR`, or any ASE-readable format).
- Defect action: substitution (`replace_atom` / `replace_atoms_multiple`) or vacancy (`create_vacancy` / `create_vacancy_by_element` / `create_vacancies_multiple` / `create_surface_vacancy`).
- Thermodynamic reference: `chemical_potentials` (eV/atom) for every element whose atom count changes.

## 2. Standard Workflow (SOP)
1. **Generate Defective Structure** using the appropriate editing tool; confirm `status == "ok"` and record the exact modified indices/elements.
2. **Compute Energies** of both perfect and defective cells under identical `ENCUT`, functional, and `KPOINTS` (via `vasp_submit_job` → `vasp_check_job_status` → `vasp_parse_results`).
3. **Compute Formation Energy & Concentration**:
   - `calculate_defect_formation_energy_full(perfect_path, defect_path, perfect_energy_ev, defect_energy_ev, chemical_potentials, temperature)`
   - Alternatively use the standalone analytical tools (`calculate_vacancy_formation_energy`, `calculate_substitution_formation_energy`, `calculate_interstitial_formation_energy`).

## 3. Acceptance Criteria
- All atom indices are validated 0-based integers within `[0, n_atoms - 1]`.
- Every changed species has an explicit chemical potential supplied.
- Output includes `species_delta`, `formation_energy_ev`, `temperature_k`, and `concentration_per_site`.
