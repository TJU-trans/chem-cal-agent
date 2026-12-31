"""SQLite-backed knowledge base manager with fixed SQL syntax and safe connections."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ExperimentalData(BaseModel):
    """Structured experimental measurement record."""

    material_id: str
    material_composition: str
    crystal_structure: str = "unknown"
    synthesis_method: str = "unknown"
    experimental_conditions: Dict[str, Any] = Field(default_factory=dict)
    measured_properties: Dict[str, float] = Field(default_factory=dict)
    measurement_uncertainty: Dict[str, float] = Field(default_factory=dict)
    data_source: str = "user_import"
    date_collected: str = Field(default_factory=_utc_now)
    researcher: str = "anonymous"
    notes: str = ""


class ComputationalResult(BaseModel):
    """Structured computational calculation record."""

    calculation_id: str
    material_id: str
    calculation_type: str = "DFT"
    software: str = "VASP"
    input_parameters: Dict[str, Any] = Field(default_factory=dict)
    computed_properties: Dict[str, float] = Field(default_factory=dict)
    convergence_info: Dict[str, Any] = Field(default_factory=dict)
    computational_cost: Dict[str, float] = Field(default_factory=dict)
    date_completed: str = Field(default_factory=_utc_now)
    researcher: str = "anonymous"
    validation_status: str = "unvalidated"


class KnowledgeEntry(BaseModel):
    """Discovered structure-property relationship entry."""

    knowledge_id: str
    material_class: str
    property_relationship: str
    mathematical_model: str
    confidence_score: float
    supporting_data: List[str] = Field(default_factory=list)
    creation_date: str = Field(default_factory=_utc_now)
    last_updated: str = Field(default_factory=_utc_now)
    expert_validation: bool = False


class DatabaseManager:
    """Thread-friendly SQLite database manager for materials data and knowledge."""

    def __init__(self, db_path: str | Path = "work/chemistry_knowledge.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_database()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def initialize_database(self) -> None:
        """Create schema tables using valid SQL `--` comments."""
        with closing(self._connect()) as conn:
            cursor = conn.cursor()

            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS experimental_data (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    material_id TEXT UNIQUE NOT NULL,
                    composition TEXT NOT NULL,
                    structure TEXT,
                    synthesis_method TEXT,
                    experimental_conditions TEXT,  -- JSON object
                    measured_properties TEXT,      -- JSON object
                    uncertainty TEXT,              -- JSON object
                    data_source TEXT,
                    date_collected TEXT,
                    researcher TEXT,
                    notes TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS computational_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    calculation_id TEXT UNIQUE NOT NULL,
                    material_id TEXT NOT NULL,
                    calculation_type TEXT,
                    software TEXT,
                    input_parameters TEXT,         -- JSON object
                    computed_properties TEXT,      -- JSON object
                    convergence_info TEXT,         -- JSON object
                    computational_cost TEXT,       -- JSON object
                    date_completed TEXT,
                    researcher TEXT,
                    validation_status TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS knowledge_base (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    knowledge_id TEXT UNIQUE NOT NULL,
                    material_class TEXT,
                    property_relationship TEXT,
                    mathematical_model TEXT,
                    confidence_score REAL,
                    supporting_data TEXT,          -- JSON array
                    creation_date TEXT,
                    last_updated TEXT,
                    expert_validation INTEGER DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS material_features (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    material_id TEXT UNIQUE NOT NULL,
                    composition TEXT,              -- raw chemical formula
                    structure TEXT,
                    data_type TEXT,                -- experimental or computational
                    source_id TEXT,                -- original record ID
                    features_json TEXT,            -- serialized feature vector
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.commit()

    def add_experimental_data(self, record: ExperimentalData) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO experimental_data (
                    material_id, composition, structure, synthesis_method,
                    experimental_conditions, measured_properties, uncertainty,
                    data_source, date_collected, researcher, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(material_id) DO UPDATE SET
                    composition=excluded.composition,
                    structure=excluded.structure,
                    synthesis_method=excluded.synthesis_method,
                    experimental_conditions=excluded.experimental_conditions,
                    measured_properties=excluded.measured_properties,
                    uncertainty=excluded.uncertainty,
                    data_source=excluded.data_source,
                    date_collected=excluded.date_collected,
                    researcher=excluded.researcher,
                    notes=excluded.notes
                """,
                (
                    record.material_id,
                    record.material_composition,
                    record.crystal_structure,
                    record.synthesis_method,
                    json.dumps(record.experimental_conditions, ensure_ascii=False),
                    json.dumps(record.measured_properties, ensure_ascii=False),
                    json.dumps(record.measurement_uncertainty, ensure_ascii=False),
                    record.data_source,
                    record.date_collected,
                    record.researcher,
                    record.notes,
                ),
            )
            conn.commit()

    def add_computational_result(self, record: ComputationalResult) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO computational_results (
                    calculation_id, material_id, calculation_type, software,
                    input_parameters, computed_properties, convergence_info,
                    computational_cost, date_completed, researcher, validation_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(calculation_id) DO UPDATE SET
                    material_id=excluded.material_id,
                    calculation_type=excluded.calculation_type,
                    software=excluded.software,
                    input_parameters=excluded.input_parameters,
                    computed_properties=excluded.computed_properties,
                    convergence_info=excluded.convergence_info,
                    computational_cost=excluded.computational_cost,
                    date_completed=excluded.date_completed,
                    researcher=excluded.researcher,
                    validation_status=excluded.validation_status
                """,
                (
                    record.calculation_id,
                    record.material_id,
                    record.calculation_type,
                    record.software,
                    json.dumps(record.input_parameters, ensure_ascii=False),
                    json.dumps(record.computed_properties, ensure_ascii=False),
                    json.dumps(record.convergence_info, ensure_ascii=False),
                    json.dumps(record.computational_cost, ensure_ascii=False),
                    record.date_completed,
                    record.researcher,
                    record.validation_status,
                ),
            )
            conn.commit()

    def add_knowledge_entry(self, entry: KnowledgeEntry) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO knowledge_base (
                    knowledge_id, material_class, property_relationship,
                    mathematical_model, confidence_score, supporting_data,
                    creation_date, last_updated, expert_validation
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(knowledge_id) DO UPDATE SET
                    material_class=excluded.material_class,
                    property_relationship=excluded.property_relationship,
                    mathematical_model=excluded.mathematical_model,
                    confidence_score=excluded.confidence_score,
                    supporting_data=excluded.supporting_data,
                    last_updated=excluded.last_updated,
                    expert_validation=excluded.expert_validation
                """,
                (
                    entry.knowledge_id,
                    entry.material_class,
                    entry.property_relationship,
                    entry.mathematical_model,
                    float(entry.confidence_score),
                    json.dumps(entry.supporting_data, ensure_ascii=False),
                    entry.creation_date,
                    entry.last_updated,
                    int(entry.expert_validation),
                ),
            )
            conn.commit()

    def upsert_material_features(
        self,
        material_id: str,
        composition: str,
        structure: str,
        data_type: str,
        source_id: str,
        features: Dict[str, float],
    ) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO material_features (
                    material_id, composition, structure, data_type, source_id, features_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(material_id) DO UPDATE SET
                    composition=excluded.composition,
                    structure=excluded.structure,
                    data_type=excluded.data_type,
                    source_id=excluded.source_id,
                    features_json=excluded.features_json,
                    updated_at=excluded.updated_at
                """,
                (
                    material_id,
                    composition,
                    structure,
                    data_type,
                    source_id,
                    json.dumps(features, ensure_ascii=False),
                    _utc_now(),
                ),
            )
            conn.commit()

    def get_experimental_records(self) -> List[Dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM experimental_data ORDER BY id").fetchall()
        out = []
        for r in rows:
            out.append(
                {
                    "material_id": r["material_id"],
                    "composition": r["composition"],
                    "structure": r["structure"] or "unknown",
                    "synthesis_method": r["synthesis_method"] or "unknown",
                    "experimental_conditions": json.loads(r["experimental_conditions"] or "{}"),
                    "measured_properties": json.loads(r["measured_properties"] or "{}"),
                    "uncertainty": json.loads(r["uncertainty"] or "{}"),
                    "data_source": r["data_source"] or "",
                    "date_collected": r["date_collected"] or "",
                    "researcher": r["researcher"] or "",
                    "notes": r["notes"] or "",
                }
            )
        return out

    def get_computational_records(self) -> List[Dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM computational_results ORDER BY id").fetchall()
        out = []
        for r in rows:
            out.append(
                {
                    "calculation_id": r["calculation_id"],
                    "material_id": r["material_id"],
                    "calculation_type": r["calculation_type"] or "DFT",
                    "software": r["software"] or "VASP",
                    "input_parameters": json.loads(r["input_parameters"] or "{}"),
                    "computed_properties": json.loads(r["computed_properties"] or "{}"),
                    "convergence_info": json.loads(r["convergence_info"] or "{}"),
                    "computational_cost": json.loads(r["computational_cost"] or "{}"),
                    "date_completed": r["date_completed"] or "",
                    "researcher": r["researcher"] or "",
                    "validation_status": r["validation_status"] or "unvalidated",
                }
            )
        return out

    def get_knowledge_entries(self) -> List[Dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM knowledge_base ORDER BY confidence_score DESC").fetchall()
        out = []
        for r in rows:
            out.append(
                {
                    "knowledge_id": r["knowledge_id"],
                    "material_class": r["material_class"] or "",
                    "property_relationship": r["property_relationship"] or "",
                    "mathematical_model": r["mathematical_model"] or "",
                    "confidence_score": float(r["confidence_score"] or 0.0),
                    "supporting_data": json.loads(r["supporting_data"] or "[]"),
                    "creation_date": r["creation_date"] or "",
                    "last_updated": r["last_updated"] or "",
                    "expert_validation": bool(r["expert_validation"]),
                }
            )
        return out

    def search_materials(
        self,
        property_name: Optional[str] = None,
        property_range: Optional[Tuple[float, float]] = None,
        material_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        records = self.get_experimental_records()
        results = []
        for rec in records:
            if material_id and rec["material_id"] != material_id:
                continue
            props = rec["measured_properties"]
            if property_name:
                if property_name not in props:
                    continue
                val = props[property_name]
                if property_range is not None:
                    low, high = property_range
                    if not (low <= val <= high):
                        continue
            results.append(rec)
        return results

    def get_similar_materials(
        self,
        target_composition: str,
        max_results: int = 5,
    ) -> List[Dict[str, Any]]:
        from .learning import parse_formula_elements

        target_el = set(parse_formula_elements(target_composition).keys())
        scored: List[Tuple[float, Dict[str, Any]]] = []
        for rec in self.get_experimental_records():
            rec_el = set(parse_formula_elements(rec["composition"]).keys())
            if not target_el and not rec_el:
                sim = 0.0
            else:
                union = target_el | rec_el
                sim = len(target_el & rec_el) / len(union) if union else 0.0
            enriched = dict(rec)
            enriched["similarity"] = round(sim, 4)
            scored.append((sim, enriched))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in scored[:max_results]]

    def get_table_counts(self) -> Dict[str, int]:
        with closing(self._connect()) as conn:
            return {
                "experimental_data": conn.execute("SELECT COUNT(*) FROM experimental_data").fetchone()[0],
                "computational_results": conn.execute("SELECT COUNT(*) FROM computational_results").fetchone()[0],
                "knowledge_base": conn.execute("SELECT COUNT(*) FROM knowledge_base").fetchone()[0],
                "material_features": conn.execute("SELECT COUNT(*) FROM material_features").fetchone()[0],
            }

    def export_data(self, output_path: str | Path) -> str:
        out = {
            "experimental_data": self.get_experimental_records(),
            "computational_results": self.get_computational_records(),
            "knowledge_base": self.get_knowledge_entries(),
        }
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        return str(path)
