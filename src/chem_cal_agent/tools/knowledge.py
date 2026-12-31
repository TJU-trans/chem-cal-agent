"""Knowledge base, parameter recommendation, and ML prediction MCP tools."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import get_config
from ..knowledge import (
    ChemistryLearningSystem,
    DatabaseManager,
    DataInputProcessor,
    DataQualityAssessment,
    IntelligentParameterRecommender,
)
from ..schemas import error_response, invalid_input_response, ok_response


@dataclass
class KnowledgeContext:
    db_manager: DatabaseManager
    data_processor: DataInputProcessor
    learning_system: ChemistryLearningSystem
    recommender: IntelligentParameterRecommender


_CONTEXT: Optional[KnowledgeContext] = None
_CONTEXT_DB_PATH: Optional[str] = None


def get_knowledge_context(db_path: Optional[str | Path] = None) -> KnowledgeContext:
    """Lazy-initialize knowledge components without import-time DB side effects."""
    global _CONTEXT, _CONTEXT_DB_PATH
    resolved = str(Path(db_path) if db_path is not None else get_config().db_path)
    if _CONTEXT is None or _CONTEXT_DB_PATH != resolved:
        db = DatabaseManager(resolved)
        proc = DataInputProcessor(db)
        ls = ChemistryLearningSystem(db)
        rec = IntelligentParameterRecommender(db, ls)
        _CONTEXT = KnowledgeContext(db, proc, ls, rec)
        _CONTEXT_DB_PATH = resolved
    return _CONTEXT


def reset_knowledge_context() -> None:
    """Reset the singleton context (used in isolated tests)."""
    global _CONTEXT, _CONTEXT_DB_PATH
    _CONTEXT = None
    _CONTEXT_DB_PATH = None


def import_experimental_data(
    data_file_path: str,
    material_id_column: str = "material_id",
    composition_column: str = "composition",
    property_columns: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Import experimental data (CSV/JSON/Excel) into the knowledge base with real column mapping."""
    ctx = get_knowledge_context()
    res = ctx.data_processor.auto_detect_and_import(
        Path(data_file_path),
        material_id_column=material_id_column,
        composition_column=composition_column,
        property_columns=property_columns,
    )
    if not res.is_valid:
        return invalid_input_response(
            "DATA_IMPORT_FAILED",
            "; ".join(res.errors) or "Data import failed validation.",
            "Check file path, column names, and chemical formula syntax.",
            errors=res.errors,
            warnings=res.warnings,
        )
    return ok_response(
        f"Imported {res.cleaned_data.get('saved_rows', 0)} experimental record(s).",
        records_imported=res.cleaned_data.get("saved_rows", 0),
        errors=res.errors,
        warnings=res.warnings,
        summary=res.cleaned_data,
    )


def import_computational_results(
    calculation_directory: str,
    material_id: str,
    calculation_type: str = "DFT",
) -> Dict[str, Any]:
    """Parse and store converged VASP calculation outputs from calculation_directory."""
    ctx = get_knowledge_context()
    res = ctx.data_processor.process_vasp_calculation_results(
        Path(calculation_directory),
        material_id=material_id,
        calculation_type=calculation_type,
    )
    if not res.is_valid:
        return invalid_input_response(
            "COMP_IMPORT_FAILED",
            "; ".join(res.errors) or "Failed to import computational results.",
            "Verify that calculation_directory contains a valid, completed OUTCAR.",
            errors=res.errors,
        )
    return ok_response(
        f"Imported computational result for {material_id}.",
        warnings=res.warnings,
        summary=res.cleaned_data,
    )


def train_property_prediction_model(
    target_property: str,
    material_class: str = "all",
    min_samples: int = 5,
) -> Dict[str, Any]:
    """Train a scikit-learn regression model using real ASE-backed composition features."""
    ctx = get_knowledge_context()
    try:
        res = ctx.learning_system.train_property_prediction_model(
            target_property=target_property,
            material_class=material_class,
            min_samples=min_samples,
        )
    except ValueError as exc:
        return invalid_input_response(
            "INSUFFICIENT_DATA",
            str(exc),
            "Import more experimental records containing the target property before training.",
        )
    return ok_response(
        f"Trained {res.model_type} for '{target_property}' on {res.training_data_size} samples.",
        **res.to_dict(),
    )


def predict_material_property(
    composition: str,
    crystal_structure: str,
    target_property: str,
    material_class: str = "all",
) -> Dict[str, Any]:
    """Predict a material property using a previously trained ML model."""
    ctx = get_knowledge_context()
    try:
        pred = ctx.learning_system.predict_property(
            composition=composition,
            crystal_structure=crystal_structure,
            target_property=target_property,
            material_class=material_class,
        )
    except KeyError as exc:
        return error_response(
            "MODEL_NOT_TRAINED",
            str(exc),
            fix_hint="Call train_property_prediction_model first.",
        )
    return ok_response(
        f"Predicted {target_property} for {composition}: {pred['predicted_value']}.",
        composition=composition,
        crystal_structure=crystal_structure,
        target_property=target_property,
        **pred,
    )


def recommend_calculation_parameters(
    composition: str,
    crystal_structure: str = "unknown",
    calculation_type: str = "optimization",
    accuracy_level: str = "standard",
    system_type: str = "bulk",
) -> Dict[str, Any]:
    """Recommend VASP calculation parameters with physics guardrails for bulk/slab/molecule."""
    ctx = get_knowledge_context()
    rec = ctx.recommender.recommend_vasp_parameters(
        material_info={"composition": composition, "structure": crystal_structure},
        calculation_type=calculation_type,
        accuracy_level=accuracy_level,
        system_type=system_type,
    )
    return ok_response(
        f"Generated {accuracy_level} VASP recommendations for {composition} ({system_type}).",
        **rec.to_dict(),
    )


def discover_material_knowledge(
    min_correlation: float = 0.5,
    min_samples: int = 4,
    save_to_database: bool = True,
) -> Dict[str, Any]:
    """Discover Pearson correlations among stored experimental material properties."""
    ctx = get_knowledge_context()
    rels = ctx.learning_system.discover_property_relationships(
        min_correlation=min_correlation,
        min_samples=min_samples,
        save_to_database=save_to_database,
    )
    return ok_response(
        f"Discovered {len(rels)} property relationship(s).",
        relationships_found=len(rels),
        relationships=[r.to_dict() for r in rels],
    )


def search_similar_materials(
    target_composition: str,
    property_name: Optional[str] = None,
    max_results: int = 5,
) -> Dict[str, Any]:
    """Search the knowledge base for compositionally similar materials."""
    ctx = get_knowledge_context()
    matches = ctx.db_manager.get_similar_materials(target_composition, max_results=max_results)
    if property_name:
        matches = [m for m in matches if property_name in m.get("measured_properties", {})]
    return ok_response(
        f"Found {len(matches)} similar material record(s).",
        target_composition=target_composition,
        matches=matches,
    )


def recommend_materials_for_properties(
    target_properties: Dict[str, float],
    top_n: int = 5,
) -> Dict[str, Any]:
    """Rank stored materials by normalized proximity to desired target property values."""
    if not target_properties:
        return invalid_input_response(
            "EMPTY_TARGETS",
            "target_properties must not be empty.",
            "Pass a mapping like {'band_gap': 1.8}.",
        )
    ctx = get_knowledge_context()
    scored = []
    for rec in ctx.db_manager.get_experimental_records():
        mp = rec.get("measured_properties", {})
        common = [k for k in target_properties if k in mp]
        if not common:
            continue
        err = sum(
            abs(float(mp[k]) - float(target_properties[k])) / max(abs(float(target_properties[k])), 1e-6)
            for k in common
        ) / len(common)
        scored.append(
            {
                "material_id": rec["material_id"],
                "composition": rec["composition"],
                "score": round(1.0 / (1.0 + err), 4),
                "matched_properties": {k: mp[k] for k in common},
            }
        )
    scored.sort(key=lambda x: x["score"], reverse=True)
    return ok_response(
        f"Ranked {len(scored[:top_n])} candidate material(s).",
        recommendations=scored[:top_n],
    )


def update_knowledge_base() -> Dict[str, Any]:
    """Rebuild the material feature index and return database table counts."""
    ctx = get_knowledge_context()
    indexed = ctx.learning_system.refresh_feature_index()
    counts = ctx.db_manager.get_table_counts()
    return ok_response(
        f"Knowledge base updated ({indexed} material feature vectors indexed).",
        indexed_materials=indexed,
        table_counts=counts,
    )


def get_material_data_quality(material_id: str) -> Dict[str, Any]:
    """Evaluate completeness, consistency, and uncertainty for a stored material ID."""
    ctx = get_knowledge_context()
    report = DataQualityAssessment.assess_experimental_data_quality(material_id, ctx.db_manager)
    return ok_response(
        f"Data quality score for '{material_id}': {report['quality_score']:.3f}.",
        **report,
    )
