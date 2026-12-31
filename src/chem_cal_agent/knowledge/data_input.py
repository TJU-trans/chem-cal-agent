"""Data ingestion, validation, VASP directory parsing, and quality assessment."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from pydantic import BaseModel, Field

from .database import ComputationalResult, DatabaseManager, ExperimentalData
from .learning import parse_formula_elements

_META_COLUMNS = {
    "material_id",
    "composition",
    "crystal_structure",
    "structure",
    "material_type",
    "synthesis_method",
    "data_source",
    "date_collected",
    "researcher",
    "notes",
}


class DataValidationResult(BaseModel):
    """Structured outcome for data ingestion calls."""

    is_valid: bool
    errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    cleaned_data: Dict[str, Any] = Field(default_factory=dict)


class DataInputProcessor:
    """Validate and ingest CSV, JSON, Excel (optional), and VASP outputs."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self.db_manager = db_manager

    @staticmethod
    def validate_material_composition(composition: str) -> bool:
        if not composition or not isinstance(composition, str):
            return False
        parsed = parse_formula_elements(composition)
        return len(parsed) > 0

    @staticmethod
    def validate_property_value(value: Any, property_name: str = "") -> Tuple[bool, Optional[float]]:
        if value is None or (isinstance(value, str) and not value.strip()):
            return False, None
        try:
            fval = float(value)
        except (TypeError, ValueError):
            return False, None
        if math.isnan(fval) or math.isinf(fval):
            return False, None
        # Basic non-negative checks for common physical properties
        pname = property_name.lower()
        if pname in ("density", "band_gap", "melting_point", "hardness") and fval < 0:
            return False, None
        return True, fval

    def process_csv_experimental_data(
        self,
        file_path: Path,
        material_id_column: str = "material_id",
        composition_column: str = "composition",
        property_columns: Optional[List[str]] = None,
    ) -> DataValidationResult:
        errors: List[str] = []
        warnings: List[str] = []
        saved_rows = 0

        try:
            df = pd.read_csv(file_path)
        except Exception as exc:
            return DataValidationResult(is_valid=False, errors=[f"Failed to read CSV: {exc}"])

        if material_id_column not in df.columns:
            errors.append(f"Missing material_id column: {material_id_column!r}")
        if composition_column not in df.columns:
            errors.append(f"Missing composition column: {composition_column!r}")
        if errors:
            return DataValidationResult(is_valid=False, errors=errors)

        if property_columns:
            missing_props = [c for c in property_columns if c not in df.columns]
            if missing_props:
                warnings.append(f"Requested property columns not found and skipped: {missing_props}")
            prop_cols = [c for c in property_columns if c in df.columns]
        else:
            reserved = _META_COLUMNS | {material_id_column, composition_column}
            prop_cols = [c for c in df.columns if c not in reserved]

        for idx, row in df.iterrows():
            mat_id = str(row[material_id_column]).strip()
            comp = str(row[composition_column]).strip()
            if not mat_id or mat_id.lower() == "nan":
                errors.append(f"Row {idx}: empty material_id")
                continue
            if not self.validate_material_composition(comp):
                errors.append(f"Row {idx}: invalid chemical composition {comp!r}")
                continue

            props: Dict[str, float] = {}
            for col in prop_cols:
                ok, num = self.validate_property_value(row[col], col)
                if ok and num is not None:
                    props[col] = num

            struct = str(row.get("crystal_structure", row.get("structure", "unknown"))).strip()
            if struct.lower() == "nan":
                struct = "unknown"
            method = str(row.get("synthesis_method", "unknown")).strip()
            if method.lower() == "nan":
                method = "unknown"
            notes = str(row.get("notes", "")).strip()
            if notes.lower() == "nan":
                notes = ""

            rec = ExperimentalData(
                material_id=mat_id,
                material_composition=comp,
                crystal_structure=struct,
                synthesis_method=method,
                measured_properties=props,
                data_source=file_path.name,
                notes=notes,
            )
            self.db_manager.add_experimental_data(rec)
            saved_rows += 1

        return DataValidationResult(
            is_valid=saved_rows > 0,
            errors=errors,
            warnings=warnings,
            cleaned_data={
                "saved_rows": saved_rows,
                "total_rows": int(len(df)),
                "material_id_column": material_id_column,
                "composition_column": composition_column,
                "property_columns": prop_cols,
            },
        )

    def process_json_experimental_data(
        self,
        file_path: Path,
        material_id_column: str = "material_id",
        composition_column: str = "composition",
        property_columns: Optional[List[str]] = None,
    ) -> DataValidationResult:
        errors: List[str] = []
        warnings: List[str] = []
        saved_rows = 0

        try:
            raw = json.loads(file_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return DataValidationResult(is_valid=False, errors=[f"Failed to read JSON: {exc}"])

        records = raw if isinstance(raw, list) else raw.get("records", raw.get("materials", []))
        if not isinstance(records, list):
            return DataValidationResult(
                is_valid=False,
                errors=["JSON must be a list of records or contain a 'records'/'materials' list."],
            )

        for idx, item in enumerate(records):
            if not isinstance(item, dict):
                errors.append(f"Item {idx}: expected JSON object")
                continue
            mat_id = str(item.get(material_id_column, "")).strip()
            comp = str(item.get(composition_column, "")).strip()
            if not mat_id or not self.validate_material_composition(comp):
                errors.append(f"Item {idx}: missing material_id or invalid composition ({comp!r})")
                continue

            props_src = item.get("measured_properties")
            props: Dict[str, float] = {}
            if isinstance(props_src, dict):
                for k, v in props_src.items():
                    if property_columns and k not in property_columns:
                        continue
                    ok, num = self.validate_property_value(v, k)
                    if ok and num is not None:
                        props[k] = num
            else:
                keys = property_columns or [
                    k for k in item.keys() if k not in (_META_COLUMNS | {material_id_column, composition_column})
                ]
                for k in keys:
                    if k in item:
                        ok, num = self.validate_property_value(item[k], k)
                        if ok and num is not None:
                            props[k] = num

            rec = ExperimentalData(
                material_id=mat_id,
                material_composition=comp,
                crystal_structure=str(item.get("crystal_structure", item.get("structure", "unknown"))),
                synthesis_method=str(item.get("synthesis_method", "unknown")),
                measured_properties=props,
                data_source=file_path.name,
                notes=str(item.get("notes", "")),
            )
            self.db_manager.add_experimental_data(rec)
            saved_rows += 1

        return DataValidationResult(
            is_valid=saved_rows > 0,
            errors=errors,
            warnings=warnings,
            cleaned_data={"saved_rows": saved_rows, "total_rows": len(records)},
        )

    @staticmethod
    def parse_outcar_summary(outcar_path: Path) -> Dict[str, Any]:
        """Lightweight regex parser for VASP OUTCAR (no pymatgen required)."""
        text = outcar_path.read_text(encoding="utf-8", errors="replace")
        energies = re.findall(r"free\s+energy\s+TOTEN\s*=\s*(-?\d+\.\d+)", text)
        e_sigma0 = re.findall(r"energy\s*\(sigma->0\)\s*=\s*(-?\d+\.\d+)", text)
        fermi = re.findall(r"E-fermi\s*:\s*(-?\d+\.\d+)", text)
        encut = re.findall(r"ENCUT\s*=\s*(\d+\.?\d*)", text)
        converged = "reached required accuracy" in text.lower()
        return {
            "final_energy_ev": float(e_sigma0[-1]) if e_sigma0 else (float(energies[-1]) if energies else None),
            "toten_ev": float(energies[-1]) if energies else None,
            "fermi_energy_ev": float(fermi[-1]) if fermi else None,
            "encut_ev": float(encut[-1]) if encut else None,
            "converged": converged,
            "n_ionic_steps": len(energies),
        }

    def process_vasp_calculation_results(
        self,
        calculation_dir: Path,
        material_id: str,
        calculation_type: str = "DFT",
    ) -> DataValidationResult:
        outcar = calculation_dir / "OUTCAR"
        if not outcar.is_file():
            return DataValidationResult(
                is_valid=False,
                errors=[f"OUTCAR not found in {calculation_dir}"],
            )
        summary = self.parse_outcar_summary(outcar)
        if summary["final_energy_ev"] is None:
            return DataValidationResult(
                is_valid=False,
                errors=["Could not extract final energy from OUTCAR; refusing to store placeholder 0.0."],
                cleaned_data=summary,
            )

        props: Dict[str, float] = {"final_energy_ev": float(summary["final_energy_ev"])}
        if summary["fermi_energy_ev"] is not None:
            props["fermi_energy_ev"] = float(summary["fermi_energy_ev"])

        params: Dict[str, Any] = {}
        if summary["encut_ev"] is not None:
            params["ENCUT"] = float(summary["encut_ev"])

        calc_id = f"{material_id}_{calculation_type}_{calculation_dir.name}"
        rec = ComputationalResult(
            calculation_id=calc_id,
            material_id=material_id,
            calculation_type=calculation_type,
            software="VASP",
            input_parameters=params,
            computed_properties=props,
            convergence_info={
                "converged": summary["converged"],
                "n_ionic_steps": summary["n_ionic_steps"],
            },
            validation_status="validated" if summary["converged"] else "unconverged",
        )
        self.db_manager.add_computational_result(rec)
        return DataValidationResult(
            is_valid=True,
            warnings=[] if summary["converged"] else ["OUTCAR did not report 'reached required accuracy'."],
            cleaned_data={"saved_rows": 1, "calculation_id": calc_id, **summary},
        )

    def auto_detect_and_import(
        self,
        data_path: Path,
        material_id: Optional[str] = None,
        material_id_column: str = "material_id",
        composition_column: str = "composition",
        property_columns: Optional[List[str]] = None,
    ) -> DataValidationResult:
        if not data_path.exists():
            return DataValidationResult(is_valid=False, errors=[f"Path does not exist: {data_path}"])

        suffix = data_path.suffix.lower()
        if suffix == ".csv":
            return self.process_csv_experimental_data(
                data_path,
                material_id_column=material_id_column,
                composition_column=composition_column,
                property_columns=property_columns,
            )
        if suffix == ".json":
            return self.process_json_experimental_data(
                data_path,
                material_id_column=material_id_column,
                composition_column=composition_column,
                property_columns=property_columns,
            )
        if suffix == ".xlsx":
            try:
                df = pd.read_excel(data_path)
            except ImportError:
                return DataValidationResult(
                    is_valid=False,
                    errors=["Reading .xlsx requires optional dependency 'openpyxl'. Install with: pip install openpyxl"],
                )
            tmp_csv = data_path.with_suffix(".tmp.csv")
            try:
                df.to_csv(tmp_csv, index=False)
                return self.process_csv_experimental_data(
                    tmp_csv,
                    material_id_column=material_id_column,
                    composition_column=composition_column,
                    property_columns=property_columns,
                )
            finally:
                if tmp_csv.exists():
                    tmp_csv.unlink()
        if data_path.is_dir() and (data_path / "OUTCAR").is_file():
            return self.process_vasp_calculation_results(data_path, material_id or data_path.name)

        return DataValidationResult(
            is_valid=False,
            errors=[f"Unsupported format or missing OUTCAR: {data_path}"],
        )


class DataQualityAssessment:
    """Assess completeness, consistency, and uncertainty of stored material records."""

    @staticmethod
    def assess_experimental_data_quality(
        material_id: str,
        db_manager: DatabaseManager,
    ) -> Dict[str, Any]:
        exp_records = [r for r in db_manager.get_experimental_records() if r["material_id"] == material_id]
        comp_records = [r for r in db_manager.get_computational_records() if r["material_id"] == material_id]

        if not exp_records and not comp_records:
            return {
                "material_id": material_id,
                "quality_score": 0.0,
                "quality_factors": {"completeness": 0.0, "consistency": 0.0, "uncertainty": 0.0},
                "record_counts": {"experimental": 0, "computational": 0},
                "recommendations": ["Import experimental or computational records for this material."],
            }

        completeness = 0.0
        consistency = 0.7 if (exp_records or comp_records) else 0.0
        uncertainty_score = 0.6

        if exp_records:
            rec = exp_records[0]
            fields_present = sum(
                [
                    bool(rec["composition"]),
                    rec["structure"] not in ("", "unknown"),
                    len(rec["measured_properties"]) > 0,
                    len(rec["uncertainty"]) > 0,
                ]
            )
            completeness = min(1.0, fields_present / 4.0)
            if rec["uncertainty"]:
                uncertainty_score = 0.9
        if comp_records:
            validated = sum(1 for c in comp_records if c["validation_status"] == "validated")
            consistency = max(consistency, validated / len(comp_records))
            completeness = max(completeness, 0.75 if validated > 0 else 0.5)

        score = round(0.4 * completeness + 0.35 * consistency + 0.25 * uncertainty_score, 3)
        recs: List[str] = []
        if completeness < 0.75:
            recs.append("Add missing crystal structure or property measurements.")
        if consistency < 0.7:
            recs.append("Ensure computational records are converged and validated.")
        if uncertainty_score < 0.8:
            recs.append("Attach measurement uncertainties to experimental properties.")

        return {
            "material_id": material_id,
            "quality_score": score,
            "quality_factors": {
                "completeness": round(completeness, 3),
                "consistency": round(consistency, 3),
                "uncertainty": round(uncertainty_score, 3),
            },
            "record_counts": {"experimental": len(exp_records), "computational": len(comp_records)},
            "recommendations": recs,
        }
