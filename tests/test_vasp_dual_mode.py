"""Tests for dual-mode VASP tools, guardrails, convergence gates, and ReplayCache."""

from pathlib import Path

from chem_cal_agent.replay import ReplayCache
from chem_cal_agent.tools import vasp

NIOH2_CIF = Path(__file__).resolve().parents[1] / "data" / "structures" / "NiOH2_beta.cif"


def test_slab_isif_and_kpoints_guardrails(tmp_path: Path):
    bad_isif = vasp.vasp_submit_job(
        str(NIOH2_CIF),
        calculation_type="relaxation",
        system_type="slab",
        isif=3,
        work_dir=str(tmp_path),
        mode="mock",
    )
    assert bad_isif["status"] == "invalid_input"
    assert bad_isif["error_code"] == "UNSAFE_SLAB_ISIF"

    bad_kp = vasp.vasp_submit_job(
        str(NIOH2_CIF),
        calculation_type="scf",
        system_type="slab",
        kpoints_mesh=[4, 4, 4],
        work_dir=str(tmp_path),
        mode="mock",
    )
    assert bad_kp["status"] == "invalid_input"
    assert bad_kp["error_code"] == "UNSAFE_SLAB_KPOINTS"


def test_mock_async_lifecycle_and_hard_convergence_gate(tmp_path: Path):
    sub = vasp.vasp_submit_job(
        str(NIOH2_CIF),
        calculation_type="relaxation",
        system_type="slab",
        calculation_id="test_slab",
        work_dir=str(tmp_path),
        isif=2,
        mode="mock",
    )
    assert sub["status"] == "submitted"
    assert sub["isif"] == 2
    assert sub["kpoints_mesh"][2] == 1

    st = vasp.vasp_check_job_status(sub["calc_dir"], mode="mock")
    assert st["status"] == "ok" and st["job_state"] == "COMPLETED"

    parsed = vasp.vasp_parse_results(sub["calc_dir"], mode="mock")
    assert parsed["status"] == "ok"
    assert parsed["converged"] is True
    assert parsed["final_energy_ev"] is not None

    # Corrupt / unconverged OUTCAR must NEVER return 0.0 or status='ok'
    bad_dir = tmp_path / "unconverged"
    bad_dir.mkdir()
    (bad_dir / "OUTCAR").write_text(
        "free  energy   TOTEN  =  -12.345678 eV\naborting loop\n",
        encoding="utf-8",
    )
    bad_parsed = vasp.vasp_parse_results(str(bad_dir), mode="mock")
    assert bad_parsed["status"] == "failed_convergence"
    assert bad_parsed["final_energy_ev"] is None

    empty_dir = tmp_path / "corrupt"
    empty_dir.mkdir()
    (empty_dir / "OUTCAR").write_text("CORRUPTED OUTPUT", encoding="utf-8")
    corrupt_parsed = vasp.vasp_parse_results(str(empty_dir), mode="mock")
    assert corrupt_parsed["status"] == "failed_convergence"
    assert corrupt_parsed["final_energy_ev"] is None


def test_adsorption_work_function_dos_and_replay(tmp_path: Path):
    ads = vasp.calculate_adsorption_energy(
        e_complex=-101.5,
        e_substrate=-90.0,
        e_adsorbate=-10.0,
        energy_units="eV",
        e_substrate_cp=-90.1,
        e_adsorbate_cp=-10.05,
    )
    assert ads["status"] == "ok"
    assert abs(ads["e_ads_ev"] - (-1.5)) < 1e-6
    assert ads["bsse_corrected"] is True
    assert abs(ads["bsse_correction_ev"] - 0.15) < 1e-6

    dos = vasp.vasp_dos_calculation(str(NIOH2_CIF), calculation_dir=str(tmp_path / "dos"), system_type="bulk", mode="mock")
    assert dos["status"] == "ok" and Path(dos["dos_file"]).is_file()

    wf = vasp.extract_work_function(str(NIOH2_CIF), plot_file=str(tmp_path / "wf.png"), mode="mock")
    assert wf["status"] == "ok" and Path(wf["plot_file"]).is_file()

    wf_cmp = vasp.plot_work_functions([4.8, 5.2], ["Surface-A", "Surface-B"], str(tmp_path / "wf_cmp.png"))
    assert wf_cmp["status"] == "ok" and Path(wf_cmp["plot_file"]).is_file()

    # Replay cache hit/miss check
    cache = ReplayCache(tmp_path / "cache.json")
    miss = cache.execute("calculate_adsorption_energy", {"x": 1}, lambda: ads, mode="replay")
    assert miss["status"] == "error" and miss["error_code"] == "REPLAY_CACHE_MISS"

    rec = cache.execute("calculate_adsorption_energy", {"x": 1}, lambda: ads, mode="record")
    assert rec["status"] == "ok" and rec["replay_hit"] is False

    hit = cache.execute("calculate_adsorption_energy", {"x": 1}, lambda: (_ for _ in ()).throw(AssertionError()), mode="replay")
    assert hit["status"] == "ok" and hit["replay_hit"] is True
