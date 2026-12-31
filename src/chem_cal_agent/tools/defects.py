"""Compound and point-defect formation energy and equilibrium concentration tools."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

from ase.io import read

from ..knowledge.learning import parse_formula_elements
from ..schemas import (
    KB_EV_PER_K,
    convert_energy_from_ev,
    energy_to_ev,
    invalid_input_response,
    ok_response,
    resolve_existing_file,
)


def calculate_compound_formation_energy(
    compound_energy: float,
    compound_formula: str,
    element_reference_energies: Dict[str, float],
    energy_units: str = "eV",
) -> Dict[str, Any]:
    """Calculate total and per-atom formation energy of a compound.

    Formula: E_f = E_compound - sum(n_i * mu_i)
    """
    counts = parse_formula_elements(compound_formula)
    if not counts:
        return invalid_input_response(
            "INVALID_FORMULA",
            f"Could not parse chemical formula: {compound_formula!r}.",
            "Provide a valid formula such as 'Ni(OH)2' or 'Fe2O3'.",
        )
    missing = [el for el in counts if el not in element_reference_energies]
    if missing:
        return invalid_input_response(
            "MISSING_REFERENCE_ENERGIES",
            f"Missing reference energies for elements: {missing}.",
            "Supply elemental reference energy per atom for every element in compound_formula.",
        )

    try:
        e_comp_ev = energy_to_ev(compound_energy, energy_units)
        ref_sum_ev = sum(
            cnt * energy_to_ev(element_reference_energies[el], energy_units)
            for el, cnt in counts.items()
        )
    except ValueError as exc:
        return invalid_input_response("INVALID_UNIT", str(exc), "Use eV, Ha, kJ/mol, or kcal/mol.")

    total_atoms = sum(counts.values())
    ef_ev = e_comp_ev - ref_sum_ev
    ef_per_atom_ev = ef_ev / total_atoms
    return ok_response(
        f"Formation energy of {compound_formula}: {ef_ev:.4f} eV ({ef_per_atom_ev:.4f} eV/atom).",
        formula=compound_formula,
        total_atoms=total_atoms,
        formation_energy_ev=round(ef_ev, 6),
        formation_energy_per_atom_ev=round(ef_per_atom_ev, 6),
        formation_energy_input_unit=round(convert_energy_from_ev(ef_ev, energy_units), 6),
        energy_units=energy_units,
        sign_convention="negative = thermodynamically favorable relative to references",
    )


def calculate_vacancy_formation_energy(
    perfect_energy: float,
    defect_energy: float,
    element_chemical_potential: float,
    element_symbol: str = "X",
    energy_units: str = "eV",
) -> Dict[str, Any]:
    """Calculate single vacancy formation energy.

    Formula: E_f(V_X) = E_defect - E_perfect + mu_X
    """
    try:
        e_perf = energy_to_ev(perfect_energy, energy_units)
        e_def = energy_to_ev(defect_energy, energy_units)
        mu = energy_to_ev(element_chemical_potential, energy_units)
    except ValueError as exc:
        return invalid_input_response("INVALID_UNIT", str(exc), "Use eV, Ha, kJ/mol, or kcal/mol.")

    ef_ev = e_def - e_perf + mu
    return ok_response(
        f"Vacancy formation energy E_f(V_{element_symbol}) = {ef_ev:.4f} eV.",
        defect_type="vacancy",
        element_symbol=element_symbol,
        formation_energy_ev=round(ef_ev, 6),
        formation_energy_input_unit=round(convert_energy_from_ev(ef_ev, energy_units), 6),
        energy_units=energy_units,
    )


def calculate_substitution_formation_energy(
    perfect_energy: float,
    defect_energy: float,
    host_element_symbol: str,
    dopant_element_symbol: str,
    host_chemical_potential: float,
    dopant_chemical_potential: float,
    energy_units: str = "eV",
) -> Dict[str, Any]:
    """Calculate substitutional defect formation energy.

    Formula: E_f(D_H) = E_defect - E_perfect + mu_host - mu_dopant
    """
    try:
        e_perf = energy_to_ev(perfect_energy, energy_units)
        e_def = energy_to_ev(defect_energy, energy_units)
        mu_h = energy_to_ev(host_chemical_potential, energy_units)
        mu_d = energy_to_ev(dopant_chemical_potential, energy_units)
    except ValueError as exc:
        return invalid_input_response("INVALID_UNIT", str(exc), "Use eV, Ha, kJ/mol, or kcal/mol.")

    ef_ev = e_def - e_perf + mu_h - mu_d
    return ok_response(
        f"Substitution formation energy E_f({dopant_element_symbol}_{host_element_symbol}) = {ef_ev:.4f} eV.",
        defect_type="substitution",
        host_element=host_element_symbol,
        dopant_element=dopant_element_symbol,
        formation_energy_ev=round(ef_ev, 6),
        formation_energy_input_unit=round(convert_energy_from_ev(ef_ev, energy_units), 6),
        energy_units=energy_units,
    )


def calculate_interstitial_formation_energy(
    perfect_energy: float,
    defect_energy: float,
    interstitial_element_symbol: str,
    interstitial_chemical_potential: float,
    energy_units: str = "eV",
) -> Dict[str, Any]:
    """Calculate interstitial defect formation energy.

    Formula: E_f(I_X) = E_defect - E_perfect - mu_X
    """
    try:
        e_perf = energy_to_ev(perfect_energy, energy_units)
        e_def = energy_to_ev(defect_energy, energy_units)
        mu_i = energy_to_ev(interstitial_chemical_potential, energy_units)
    except ValueError as exc:
        return invalid_input_response("INVALID_UNIT", str(exc), "Use eV, Ha, kJ/mol, or kcal/mol.")

    ef_ev = e_def - e_perf - mu_i
    return ok_response(
        f"Interstitial formation energy E_f({interstitial_element_symbol}_i) = {ef_ev:.4f} eV.",
        defect_type="interstitial",
        element_symbol=interstitial_element_symbol,
        formation_energy_ev=round(ef_ev, 6),
        formation_energy_input_unit=round(convert_energy_from_ev(ef_ev, energy_units), 6),
        energy_units=energy_units,
    )


def calculate_defect_concentration(
    formation_energy: float,
    temperature: float = 300.0,
    degeneracy_factor: float = 1.0,
    energy_units: str = "eV",
) -> Dict[str, Any]:
    """Calculate equilibrium fractional defect concentration via Boltzmann statistics.

    Formula: c = g * exp(-E_f / (k_B * T))
    """
    if temperature <= 0:
        return invalid_input_response(
            "INVALID_TEMPERATURE",
            f"Temperature must be > 0 K, got {temperature}.",
            "Provide a positive temperature in Kelvin.",
        )
    if degeneracy_factor <= 0:
        return invalid_input_response(
            "INVALID_DEGENERACY",
            f"degeneracy_factor must be > 0, got {degeneracy_factor}.",
            "Use a positive degeneracy factor (default 1.0).",
        )
    try:
        ef_ev = energy_to_ev(formation_energy, energy_units)
    except ValueError as exc:
        return invalid_input_response("INVALID_UNIT", str(exc), "Use eV, Ha, kJ/mol, or kcal/mol.")

    exponent = -ef_ev / (KB_EV_PER_K * temperature)
    # Prevent numerical overflow/underflow
    if exponent > 0:
        conc = float(min(1.0, degeneracy_factor * math.exp(min(exponent, 50.0))))
        note = "Formation energy <= 0 implies spontaneous defect formation; concentration capped at 1.0."
    elif exponent < -700:
        conc = 0.0
        note = "Formation energy is high relative to k_B*T; equilibrium concentration underflows to ~0."
    else:
        conc = float(degeneracy_factor * math.exp(exponent))
        note = "Dilute-limit Boltzmann equilibrium concentration per lattice site."

    return ok_response(
        f"Equilibrium defect concentration at {temperature:.1f} K: {conc:.4e}.",
        concentration_per_site=conc,
        temperature_k=temperature,
        formation_energy_ev=round(ef_ev, 6),
        degeneracy_factor=degeneracy_factor,
        note=note,
    )


def calculate_defect_formation_energy_full(
    perfect_structure_path: str,
    defect_structure_path: str,
    perfect_energy_ev: float,
    defect_energy_ev: float,
    chemical_potentials: Dict[str, float],
    temperature: float = 300.0,
) -> Dict[str, Any]:
    """Compute defect formation energy and concentration directly from structure pair and energies.

    Automatically detects added/removed species counts between perfect and defective cells:
    E_f = E_defect - E_perfect - sum(delta_n_i * mu_i), where delta_n_i = n_defect - n_perfect.
    """
    p_path = resolve_existing_file(perfect_structure_path)
    d_path = resolve_existing_file(defect_structure_path)
    if p_path is None or d_path is None:
        return invalid_input_response(
            "FILE_NOT_FOUND",
            "Both perfect_structure_path and defect_structure_path must exist.",
            "Check file paths and retry.",
        )

    perf = read(str(p_path))
    defe = read(str(d_path))

    def _counts(atoms: Any) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for s in atoms.get_chemical_symbols():
            out[s] = out.get(s, 0) + 1
        return out

    cp, cd = _counts(perf), _counts(defe)
    all_el = sorted(set(cp) | set(cd))
    delta = {el: cd.get(el, 0) - cp.get(el, 0) for el in all_el if cd.get(el, 0) != cp.get(el, 0)}

    missing = [el for el in delta if el not in chemical_potentials]
    if missing:
        return invalid_input_response(
            "MISSING_CHEMICAL_POTENTIALS",
            f"Missing chemical potentials for changed species: {missing}.",
            "Provide chemical potentials (eV/atom) for all elements whose counts differ.",
        )

    chem_term = sum(dn * float(chemical_potentials[el]) for el, dn in delta.items())
    ef_ev = float(defect_energy_ev) - float(perfect_energy_ev) - chem_term
    conc_res = calculate_defect_concentration(ef_ev, temperature=temperature, energy_units="eV")
    return ok_response(
        f"Defect formation energy E_f = {ef_ev:.4f} eV (delta_n={delta}).",
        species_delta=delta,
        formation_energy_ev=round(ef_ev, 6),
        concentration_per_site=conc_res.get("concentration_per_site"),
        temperature_k=temperature,
    )
