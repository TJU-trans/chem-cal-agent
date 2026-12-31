"""Tests for dual-mode atomistic simulation tools and isolated DeepMD HPC backend."""

from pathlib import Path

from chem_cal_agent.backends import deepmd_hpc
from chem_cal_agent.tools import atomistic

NIOH2_CIF = Path(__file__).resolve().parents[1] / "data" / "structures" / "NiOH2_beta.cif"


def test_all_atomistic_tools_in_mock_mode(tmp_path: Path):
    opt = atomistic.optimize_crystal_structure(str(NIOH2_CIF), output_file=str(tmp_path / "dp_opt.cif"), mode="mock")
    assert opt["status"] == "ok" and Path(opt["optimized_structure"]).is_file()

    ph = atomistic.calculate_phonon(str(NIOH2_CIF), mode="mock")
    assert ph["status"] == "ok" and ph["has_imaginary_modes"] is False

    md = atomistic.run_molecular_dynamics(str(NIOH2_CIF), steps=100, trajectory_file=str(tmp_path / "traj.xyz"), mode="mock")
    assert md["status"] == "ok" and md["n_frames"] >= 2

    md_stages = atomistic.run_molecular_dynamics(
        str(NIOH2_CIF),
        stages=[
            {"mode": "NVT", "temperature_K": 300, "runtime_ps": 0.5, "timestep_ps": 0.0005},
            {"mode": "NPT-aniso", "temperature_K": 300, "pressure": 0.0, "runtime_ps": 0.5},
        ],
        trajectory_file=str(tmp_path / "traj_ms.xyz"),
        mode="mock",
    )
    assert md_stages["status"] == "ok" and md_stages["n_stages"] == 2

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


def test_real_backend_exports_and_delegation(tmp_path: Path, monkeypatch):
    # Isolated backend must be safe to import without deepmd-kit / phonopy installed
    for fn_name in (
        "run_dp_optimize_real",
        "run_dp_phonon_real",
        "run_dp_md_real",
        "run_dp_elastic_real",
        "run_dp_neb_real",
    ):
        assert callable(getattr(deepmd_hpc, fn_name))

    # Missing model_path returns structured invalid_input (never crashes)
    missing = deepmd_hpc.run_dp_phonon_real(str(NIOH2_CIF), model_path="")
    assert missing["status"] == "invalid_input" and missing["error_code"] == "MODEL_PATH_REQUIRED"

    # Missing optional dependency with a dummy existing model file returns structured error
    dummy_model = tmp_path / "dummy.pb"
    dummy_model.write_bytes(b"placeholder")
    res_dep = deepmd_hpc.run_dp_phonon_real(str(NIOH2_CIF), model_path=str(dummy_model))
    assert res_dep["status"] == "error" and res_dep["error_code"] == "MISSING_OPTIONAL_DEPENDENCY"

    # Verify real mode delegates cleanly to all 5 functions in backends.deepmd_hpc
    called = []
    for fn_name in (
        "run_dp_optimize_real",
        "run_dp_phonon_real",
        "run_dp_md_real",
        "run_dp_elastic_real",
        "run_dp_neb_real",
    ):
        def _make_stub(name: str):
            def _stub(**kwargs):
                called.append(name)
                return {"status": "ok", "mode": "real", "delegated_to": name}
            return _stub
        monkeypatch.setattr(deepmd_hpc, fn_name, _make_stub(fn_name))

    assert atomistic.optimize_crystal_structure(str(NIOH2_CIF), model_path=str(dummy_model), mode="real")["delegated_to"] == "run_dp_optimize_real"
    assert atomistic.calculate_phonon(str(NIOH2_CIF), model_path=str(dummy_model), mode="real")["delegated_to"] == "run_dp_phonon_real"
    assert atomistic.run_molecular_dynamics(str(NIOH2_CIF), model_path=str(dummy_model), mode="real")["delegated_to"] == "run_dp_md_real"
    assert atomistic.calculate_elastic_constants(str(NIOH2_CIF), model_path=str(dummy_model), mode="real")["delegated_to"] == "run_dp_elastic_real"
    assert atomistic.run_neb(str(NIOH2_CIF), str(NIOH2_CIF), model_path=str(dummy_model), mode="real")["delegated_to"] == "run_dp_neb_real"
    assert len(called) == 5
