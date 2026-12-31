"""Tests for SQLite DB fix, real column mapping, recommender guardrails, and ASE-backed ML."""

from pathlib import Path

from chem_cal_agent.config import get_config, set_config
from chem_cal_agent.knowledge.learning import parse_formula_elements
from chem_cal_agent.tools import knowledge


def test_formula_parser_distinguishes_co_and_cu():
    parsed = parse_formula_elements("CoCuO2")
    assert parsed == {"Co": 1.0, "Cu": 1.0, "O": 2.0}
    parsed_hyd = parse_formula_elements("Ni(OH)2")
    assert parsed_hyd == {"Ni": 1.0, "O": 2.0, "H": 2.0}


def test_knowledge_pipeline_end_to_end(tmp_path: Path):
    cfg = get_config()
    old_db = cfg.db_path
    cfg.db_path = tmp_path / "test_kb.db"
    set_config(cfg)
    knowledge.reset_knowledge_context()

    try:
        # Verify custom column names are actually honored (fixing legacy bug)
        csv_path = tmp_path / "synthetic_demo.csv"
        csv_path.write_text(
            "uid,formula,structure,prop_a,prop_b\n"
            "m1,NiO,cubic,1.0,2.0\n"
            "m2,CoO,cubic,2.0,4.1\n"
            "m3,FeO,cubic,3.0,5.9\n"
            "m4,CuO,cubic,4.0,8.2\n"
            "m5,ZnO,hexagonal,5.0,10.1\n"
            "m6,MnO,cubic,6.0,12.0\n",
            encoding="utf-8",
        )
        imp = knowledge.import_experimental_data(
            str(csv_path),
            material_id_column="uid",
            composition_column="formula",
            property_columns=["prop_a", "prop_b"],
        )
        assert imp["status"] == "ok"
        assert imp["records_imported"] == 6

        # Recommender guardrail: slab must receive ISIF=2 and kz=1
        rec = knowledge.recommend_calculation_parameters(
            composition="Ni(OH)2",
            crystal_structure="trigonal",
            calculation_type="optimization",
            system_type="slab",
        )
        assert rec["status"] == "ok"
        assert rec["parameters"]["ISIF"]["recommended_value"] == 2
        assert rec["parameters"]["KPOINTS"]["recommended_value"][2] == 1

        # Train & predict on synthetic linear relationship
        tr = knowledge.train_property_prediction_model(target_property="prop_b", min_samples=5)
        assert tr["status"] == "ok"
        assert "mean_atomic_mass" in tr["feature_names"]

        pr = knowledge.predict_material_property("NiO", "cubic", "prop_b")
        assert pr["status"] == "ok"
        assert isinstance(pr["predicted_value"], float)

        disc = knowledge.discover_material_knowledge(min_correlation=0.9, min_samples=4)
        assert disc["status"] == "ok" and disc["relationships_found"] >= 1

        sim = knowledge.search_similar_materials("CoO", max_results=3)
        assert sim["status"] == "ok" and len(sim["matches"]) >= 1

        rank = knowledge.recommend_materials_for_properties({"prop_a": 3.0}, top_n=2)
        assert rank["status"] == "ok" and rank["recommendations"][0]["material_id"] == "m3"

        upd = knowledge.update_knowledge_base()
        assert upd["status"] == "ok" and upd["indexed_materials"] == 6

        qual = knowledge.get_material_data_quality("m1")
        assert qual["status"] == "ok" and qual["quality_score"] > 0
    finally:
        knowledge.reset_knowledge_context()
        cfg.db_path = old_db
        set_config(cfg)
