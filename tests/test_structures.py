"""Tests for pure beta-Ni(OH)2 CIF and all 12 ASE structure tools."""

from pathlib import Path

from ase.io import read

from chem_cal_agent.tools import structures

NIOH2_CIF = Path(__file__).resolve().parents[1] / "data" / "structures" / "NiOH2_beta.cif"


def test_pure_nioh2_cif_loads_cleanly():
    assert NIOH2_CIF.is_file()
    atoms = read(str(NIOH2_CIF))
    assert len(atoms) == 5
    assert atoms.get_chemical_formula() == "H2NiO2"


def test_supercell_slab_and_adsorbate_shift_none(tmp_path: Path):
    sc_out = tmp_path / "sc.cif"
    res_sc = structures.make_supercell_structure(str(NIOH2_CIF), [2, 2, 1], str(sc_out))
    assert res_sc["status"] == "ok"
    assert res_sc["n_atoms"] == 20

    slab_out = tmp_path / "slab.cif"
    res_slab = structures.build_surface_slab(str(sc_out), [0, 0, 1], layers=2, vacuum=15.0, output_file=str(slab_out))
    assert res_slab["status"] == "ok"
    assert res_slab["recommended_isif"] == 2

    mol_out = tmp_path / "oh.xyz"
    res_mol = structures.build_molecule_structure("OH", output_file=str(mol_out))
    assert res_mol["status"] == "ok"
    assert res_mol["n_atoms"] == 2

    # Key regression test: shift=None must NOT raise ValueError
    ads_out = tmp_path / "ads_center.cif"
    res_ads = structures.build_surface_adsorbate(str(slab_out), str(mol_out), shift=None, height=2.2, output_file=str(ads_out))
    assert res_ads["status"] == "ok"
    assert res_ads["n_atoms"] == res_slab["n_atoms"] + 2
    assert "center=" in res_ads["placement"]


def test_bulk_interface_doping_and_vacancies(tmp_path: Path):
    b1 = structures.build_bulk_structure("Ni", crystal_structure="fcc", a=3.52, cubic=True, output_file=str(tmp_path / "ni1.cif"))
    b2 = structures.build_bulk_structure("Ni", crystal_structure="fcc", a=3.54, cubic=True, output_file=str(tmp_path / "ni2.cif"))
    assert b1["status"] == "ok" and b2["status"] == "ok"

    iface = structures.build_surface_interface(b1["structure_file"], b2["structure_file"], output_file=str(tmp_path / "iface.cif"))
    assert iface["status"] == "ok"

    rep = structures.replace_atom(str(NIOH2_CIF), 0, "Fe", output_file=str(tmp_path / "rep.cif"))
    assert rep["status"] == "ok"
    assert rep["replaced"]["from"] == "Ni"

    rep_multi = structures.replace_atoms_multiple(str(NIOH2_CIF), [1, 2], ["S", "S"], output_file=str(tmp_path / "repm.cif"))
    assert rep_multi["status"] == "ok"

    bad_idx = structures.replace_atom(str(NIOH2_CIF), 99, "Fe", output_file=str(tmp_path / "bad.cif"))
    assert bad_idx["status"] == "invalid_input"

    vac = structures.create_vacancy(str(NIOH2_CIF), 3, output_file=str(tmp_path / "vac.cif"))
    assert vac["status"] == "ok" and vac["n_atoms"] == 4

    vac_el = structures.create_vacancy_by_element(str(NIOH2_CIF), "O", occurrence=2, output_file=str(tmp_path / "vac_el.cif"))
    assert vac_el["status"] == "ok" and vac_el["n_atoms"] == 4

    vac_multi = structures.create_vacancies_multiple(str(NIOH2_CIF), [3, 4], output_file=str(tmp_path / "vac_m.cif"))
    assert vac_multi["status"] == "ok" and vac_multi["n_atoms"] == 3

    surf_vac = structures.create_surface_vacancy(str(NIOH2_CIF), side="top", element_filter="H", output_file=str(tmp_path / "svac.cif"))
    assert surf_vac["status"] == "ok" and surf_vac["removed_element"] == "H"
