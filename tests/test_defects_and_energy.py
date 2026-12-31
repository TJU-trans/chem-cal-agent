"""Tests for thermodynamics and defect formation energy tools."""

from pathlib import Path

from chem_cal_agent.tools import defects, structures

NIOH2_CIF = Path(__file__).resolve().parents[1] / "data" / "structures" / "NiOH2_beta.cif"


def test_compound_and_point_defect_energies():
    comp = defects.calculate_compound_formation_energy(
        compound_energy=-25.0,
        compound_formula="Ni(OH)2",
        element_reference_energies={"Ni": -5.0, "O": -4.5, "H": -3.0},
        energy_units="eV",
    )
    assert comp["status"] == "ok"
    assert abs(comp["formation_energy_ev"] - (-5.0)) < 1e-6

    vac = defects.calculate_vacancy_formation_energy(-100.0, -94.0, -4.5, "O")
    assert vac["status"] == "ok"
    assert abs(vac["formation_energy_ev"] - 1.5) < 1e-6

    sub = defects.calculate_substitution_formation_energy(-100.0, -102.0, "Ni", "Fe", -5.0, -8.0)
    assert sub["status"] == "ok"
    assert abs(sub["formation_energy_ev"] - 1.0) < 1e-6

    inter = defects.calculate_interstitial_formation_energy(-100.0, -102.5, "H", -3.0)
    assert inter["status"] == "ok"
    assert abs(inter["formation_energy_ev"] - 0.5) < 1e-6


def test_defect_concentration_and_full_workflow(tmp_path: Path):
    conc = defects.calculate_defect_concentration(0.5, temperature=500.0)
    assert conc["status"] == "ok"
    assert 0.0 < conc["concentration_per_site"] < 1.0

    bad_t = defects.calculate_defect_concentration(0.5, temperature=-10.0)
    assert bad_t["status"] == "invalid_input"

    vac_file = tmp_path / "nioh2_vac_o.cif"
    assert structures.create_vacancy_by_element(str(NIOH2_CIF), "O", 1, str(vac_file))["status"] == "ok"

    full = defects.calculate_defect_formation_energy_full(
        str(NIOH2_CIF),
        str(vac_file),
        perfect_energy_ev=-30.0,
        defect_energy_ev=-24.0,
        chemical_potentials={"O": -4.8},
        temperature=300.0,
    )
    assert full["status"] == "ok"
    assert full["species_delta"] == {"O": -1}
    assert abs(full["formation_energy_ev"] - 1.2) < 1e-6
