"""Tests for dual-mode atomistic simulation tools (DeePMD/MD/RDF/MSD/Elastic/NEB)."""

from pathlib import Path

from chem_cal_agent.tools import atomistic

NIOH2_CIF = Path(__file__).resolve().parents[1] / "data" / "structures" / "NiOH2_beta.cif"


def test_all_atomistic_tools_in_mock_mode(tmp_path: Path):
    opt = atomistic.optimize_crystal_structure(str(NIOH2_CIF), output_file=str(tmp_path / "dp_opt.cif"), mode="mock")
    assert opt["status"] == "ok" and Path(opt["optimized_structure"]).is_file()

    ph = atomistic.calculate_phonon(str(NIOH2_CIF), mode="mock")
    assert ph["status"] == "ok" and ph["has_imaginary_modes"] is False

    md = atomistic.run_molecular_dynamics(str(NIOH2_CIF), steps=100, trajectory_file=str(tmp_path / "traj.xyz"), mode="mock")
    assert md["status"] == "ok" and md["n_frames"] >= 2

    msd = atomistic.calculate_msd(md["trajectory_file"], element="O")
    assert msd["status"] == "ok" and len(msd["msd_angstrom2"]) == md["n_frames"]

    hb = atomistic.analyze_hydrogen_bonds(str(NIOH2_CIF))
    assert hb["status"] == "ok" and isinstance(hb["hbonds"], list)

    rdf = atomistic.calculate_rdf(str(NIOH2_CIF), r_max=5.0, n_bins=40)
    assert rdf["status"] == "ok" and len(rdf["g_r"]) == 40

    rdf_plot = atomistic.plot_rdf(rdf["r_angstrom"], rdf["g_r"], output_file=str(tmp_path / "rdf.png"))
    assert rdf_plot["status"] == "ok" and Path(rdf_plot["plot_file"]).is_file()

    el = atomistic.calculate_elastic_constants(str(NIOH2_CIF), mode="mock")
    assert el["status"] == "ok" and el["bulk_modulus_gpa"] > 0

    neb = atomistic.run_neb(str(NIOH2_CIF), str(NIOH2_CIF), n_images=5, mode="mock")
    assert neb["status"] == "ok" and neb["activation_barrier_ev"] > 0
