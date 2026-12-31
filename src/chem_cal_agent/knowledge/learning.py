"""Real composition featurization (ASE-backed) and scikit-learn property prediction."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from ase.data import atomic_masses, atomic_numbers, covalent_radii
from ase.formula import Formula
from scipy.stats import pearsonr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .database import DatabaseManager, KnowledgeEntry

# Standard Pauling electronegativity lookup (common periodic-table elements)
_PAULING_EN: Dict[str, float] = {
    "H": 2.20, "Li": 0.98, "Be": 1.57, "B": 2.04, "C": 2.55, "N": 3.04, "O": 3.44, "F": 3.98,
    "Na": 0.93, "Mg": 1.31, "Al": 1.61, "Si": 1.90, "P": 2.19, "S": 2.58, "Cl": 3.16,
    "K": 0.82, "Ca": 1.00, "Sc": 1.36, "Ti": 1.54, "V": 1.63, "Cr": 1.66, "Mn": 1.55,
    "Fe": 1.83, "Co": 1.88, "Ni": 1.91, "Cu": 1.90, "Zn": 1.65, "Ga": 1.81, "Ge": 2.01,
    "As": 2.18, "Se": 2.55, "Br": 2.96, "Rb": 0.82, "Sr": 0.95, "Y": 1.22, "Zr": 1.33,
    "Nb": 1.60, "Mo": 2.16, "Ru": 2.20, "Rh": 2.28, "Pd": 2.20, "Ag": 1.93, "Cd": 1.69,
    "In": 1.78, "Sn": 1.96, "Sb": 2.05, "Te": 2.10, "I": 2.66, "Cs": 0.79, "Ba": 0.89,
    "La": 1.10, "Ce": 1.12, "Hf": 1.30, "Ta": 1.50, "W": 2.36, "Re": 1.90, "Os": 2.20,
    "Ir": 2.20, "Pt": 2.28, "Au": 2.54, "Hg": 2.00, "Pb": 2.33, "Bi": 2.02,
}

# Approximate valence electron counts for common elements
_VALENCE_E: Dict[str, int] = {
    "H": 1, "Li": 1, "Be": 2, "B": 3, "C": 4, "N": 5, "O": 6, "F": 7,
    "Na": 1, "Mg": 2, "Al": 3, "Si": 4, "P": 5, "S": 6, "Cl": 7,
    "K": 1, "Ca": 2, "Sc": 3, "Ti": 4, "V": 5, "Cr": 6, "Mn": 7,
    "Fe": 8, "Co": 9, "Ni": 10, "Cu": 11, "Zn": 12, "Ga": 3, "Ge": 4,
    "As": 5, "Se": 6, "Br": 7, "Y": 3, "Zr": 4, "Nb": 5, "Mo": 6,
    "Ru": 8, "Rh": 9, "Pd": 10, "Ag": 11, "Cd": 12, "Sn": 4,
    "Hf": 4, "Ta": 5, "W": 6, "Re": 7, "Os": 8, "Ir": 9, "Pt": 10, "Au": 11,
}

_STRUCTURE_TYPES = ("fcc", "bcc", "hcp", "cubic", "tetragonal", "orthorhombic", "hexagonal", "trigonal", "unknown")


def parse_formula_elements(composition: str) -> Dict[str, float]:
    """Parse a chemical formula accurately (e.g. 'Ni(OH)2' -> {'Ni': 1.0, 'O': 2.0, 'H': 2.0})."""
    if not composition or not isinstance(composition, str):
        return {}
    cleaned = composition.strip()
    if not cleaned:
        return {}
    try:
        counts = Formula(cleaned).count()
        # Reject unknown symbols if ASE happens to ignore them
        valid = {el: float(cnt) for el, cnt in counts.items() if el in atomic_numbers and cnt > 0}
        if valid:
            return valid
    except Exception:
        pass
    # Fallback regex for simple formulas (handles multi-letter elements like Co, Cu, Ni)
    tokens = re.findall(r"([A-Z][a-z]?)(\d*\.?\d*)", cleaned)
    result: Dict[str, float] = {}
    for el, num in tokens:
        if el in atomic_numbers:
            result[el] = result.get(el, 0.0) + (float(num) if num else 1.0)
    return result


@dataclass
class MLModelResult:
    model_type: str
    target_property: str
    feature_names: List[str]
    feature_importance: Dict[str, float]
    performance_metrics: Dict[str, float]
    cross_validation_scores: List[float]
    training_data_size: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RelationshipDiscovery:
    property1: str
    property2: str
    correlation_type: str
    correlation_value: float
    p_value: float
    sample_size: int
    confidence_level: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ChemistryLearningSystem:
    """Real compositional/structural featurization and property prediction."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self.db_manager = db_manager
        self.models: Dict[str, Pipeline] = {}
        self.feature_names_by_key: Dict[str, List[str]] = {}
        self.model_metadata: Dict[str, MLModelResult] = {}

    def extract_material_features(self, material_data: Dict[str, Any]) -> Dict[str, float]:
        features: Dict[str, float] = {}
        composition = str(material_data.get("composition", ""))
        features.update(self._extract_compositional_features(composition))
        structure = str(material_data.get("structure", "unknown"))
        features.update(self._extract_structure_features(structure))
        return features

    @staticmethod
    def _extract_compositional_features(composition: str) -> Dict[str, float]:
        counts = parse_formula_elements(composition)
        if not counts:
            return {
                "num_elements": 0.0,
                "total_atoms": 0.0,
                "mean_atomic_number": 0.0,
                "mean_atomic_mass": 0.0,
                "mean_covalent_radius": 0.0,
                "mean_electronegativity": 0.0,
                "electronegativity_range": 0.0,
                "mean_valence_electrons": 0.0,
                "mixing_entropy": 0.0,
            }

        total = sum(counts.values())
        fracs = {el: cnt / total for el, cnt in counts.items()}

        z_vals = [float(atomic_numbers[el]) for el in counts]
        m_vals = [float(atomic_masses[atomic_numbers[el]]) for el in counts]
        r_vals = [float(covalent_radii[atomic_numbers[el]]) for el in counts]
        en_vals = [float(_PAULING_EN.get(el, 1.8)) for el in counts]
        ve_vals = [float(_VALENCE_E.get(el, 4)) for el in counts]
        w_vals = [fracs[el] for el in counts]

        mixing_entropy = -sum(w * math.log(w) for w in w_vals if w > 0)

        return {
            "num_elements": float(len(counts)),
            "total_atoms": float(total),
            "mean_atomic_number": float(np.average(z_vals, weights=w_vals)),
            "mean_atomic_mass": float(np.average(m_vals, weights=w_vals)),
            "mean_covalent_radius": float(np.average(r_vals, weights=w_vals)),
            "mean_electronegativity": float(np.average(en_vals, weights=w_vals)),
            "electronegativity_range": float(max(en_vals) - min(en_vals)),
            "mean_valence_electrons": float(np.average(ve_vals, weights=w_vals)),
            "mixing_entropy": float(mixing_entropy),
        }

    @staticmethod
    def _extract_structure_features(structure: str) -> Dict[str, float]:
        s_low = (structure or "unknown").strip().lower()
        return {f"structure_{stype}": float(s_low == stype) for stype in _STRUCTURE_TYPES}

    def _prepare_training_data(
        self,
        target_property: str,
        material_class: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        records = self.db_manager.get_experimental_records()
        rows_x: List[Dict[str, float]] = []
        rows_y: List[float] = []

        for rec in records:
            if material_class and material_class.lower() not in (
                rec.get("structure", "").lower(),
                rec.get("notes", "").lower(),
                "all",
            ):
                # Do not overly filter if caller uses generic labels like 'metal'
                if material_class.lower() not in ("all", "general", "any"):
                    continue
            props = rec.get("measured_properties", {})
            if target_property not in props:
                continue
            feats = self.extract_material_features(rec)
            rows_x.append(feats)
            rows_y.append(float(props[target_property]))

        if not rows_x:
            return np.empty((0, 0)), np.empty((0,)), []

        feature_names = sorted(rows_x[0].keys())
        X = np.array([[r.get(k, 0.0) for k in feature_names] for r in rows_x], dtype=float)
        y = np.array(rows_y, dtype=float)
        return X, y, feature_names

    def train_property_prediction_model(
        self,
        target_property: str,
        material_class: Optional[str] = None,
        min_samples: int = 5,
    ) -> MLModelResult:
        X, y, feature_names = self._prepare_training_data(target_property, material_class)
        if len(y) < min_samples:
            raise ValueError(
                f"Insufficient training samples for '{target_property}': found {len(y)}, need >= {min_samples}."
            )

        if len(y) >= 12:
            model_type = "RandomForestRegressor"
            estimator = RandomForestRegressor(n_estimators=100, random_state=42)
        else:
            model_type = "Ridge"
            estimator = Ridge(alpha=1.0)

        pipe = Pipeline([("scaler", StandardScaler()), ("model", estimator)])
        n_splits = min(5, max(2, len(y) // 2)) if len(y) >= 4 else 0
        cv_scores: List[float] = []
        if n_splits >= 2:
            kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
            scores = cross_val_score(pipe, X, y, cv=kf, scoring="neg_root_mean_squared_error")
            cv_scores = [round(float(-s), 5) for s in scores]

        pipe.fit(X, y)
        preds = pipe.predict(X)
        rmse = float(np.sqrt(mean_squared_error(y, preds)))
        r2 = float(r2_score(y, preds)) if np.var(y) > 0 else 0.0

        inner = pipe.named_steps["model"]
        if hasattr(inner, "feature_importances_"):
            raw_imp = inner.feature_importances_
        else:
            raw_imp = np.abs(inner.coef_)
            denom = float(np.sum(raw_imp)) or 1.0
            raw_imp = raw_imp / denom

        feat_imp = {
            name: round(float(val), 4)
            for name, val in sorted(zip(feature_names, raw_imp), key=lambda kv: kv[1], reverse=True)
        }

        key = f"{target_property}::{(material_class or 'all').lower()}"
        self.models[key] = pipe
        self.feature_names_by_key[key] = feature_names

        result = MLModelResult(
            model_type=model_type,
            target_property=target_property,
            feature_names=feature_names,
            feature_importance=feat_imp,
            performance_metrics={"rmse": round(rmse, 5), "r2": round(r2, 5)},
            cross_validation_scores=cv_scores,
            training_data_size=int(len(y)),
        )
        self.model_metadata[key] = result
        return result

    def predict_property(
        self,
        composition: str,
        crystal_structure: str,
        target_property: str,
        material_class: Optional[str] = None,
    ) -> Dict[str, Any]:
        key = f"{target_property}::{(material_class or 'all').lower()}"
        if key not in self.models:
            # Fallback to class-agnostic model
            fallback_key = f"{target_property}::all"
            if fallback_key in self.models:
                key = fallback_key
            else:
                raise KeyError(
                    f"No trained model for target_property={target_property!r}. "
                    "Call train_property_prediction_model first."
                )

        feats = self.extract_material_features(
            {"composition": composition, "structure": crystal_structure}
        )
        feature_names = self.feature_names_by_key[key]
        x_vec = np.array([[feats.get(name, 0.0) for name in feature_names]], dtype=float)
        pred = float(self.models[key].predict(x_vec)[0])
        meta = self.model_metadata[key]
        return {
            "predicted_value": round(pred, 5),
            "model_type": meta.model_type,
            "training_r2": meta.performance_metrics.get("r2", 0.0),
            "training_rmse": meta.performance_metrics.get("rmse", 0.0),
            "features_used": feats,
        }

    def discover_property_relationships(
        self,
        min_correlation: float = 0.5,
        min_samples: int = 4,
        save_to_database: bool = False,
    ) -> List[RelationshipDiscovery]:
        records = self.db_manager.get_experimental_records()
        all_props = sorted({k for r in records for k in r.get("measured_properties", {}).keys()})
        discovered: List[RelationshipDiscovery] = []

        for i in range(len(all_props)):
            for j in range(i + 1, len(all_props)):
                p1, p2 = all_props[i], all_props[j]
                xs, ys, ids = [], [], []
                for r in records:
                    mp = r.get("measured_properties", {})
                    if p1 in mp and p2 in mp:
                        xs.append(float(mp[p1]))
                        ys.append(float(mp[p2]))
                        ids.append(r["material_id"])
                if len(xs) < min_samples or np.std(xs) == 0 or np.std(ys) == 0:
                    continue
                corr, pval = pearsonr(xs, ys)
                if abs(corr) >= min_correlation:
                    conf = round(max(0.0, min(1.0, 1.0 - float(pval))), 4)
                    rel = RelationshipDiscovery(
                        property1=p1,
                        property2=p2,
                        correlation_type="pearson",
                        correlation_value=round(float(corr), 4),
                        p_value=round(float(pval), 6),
                        sample_size=len(xs),
                        confidence_level=conf,
                    )
                    discovered.append(rel)
                    if save_to_database:
                        self.db_manager.add_knowledge_entry(
                            KnowledgeEntry(
                                knowledge_id=f"rel_{p1}_{p2}",
                                material_class="general",
                                property_relationship=f"{p1} vs {p2}",
                                mathematical_model=f"pearson_r={rel.correlation_value:.4f}",
                                confidence_score=conf,
                                supporting_data=ids,
                            )
                        )

        discovered.sort(key=lambda r: abs(r.correlation_value), reverse=True)
        return discovered

    def refresh_feature_index(self) -> int:
        count = 0
        for rec in self.db_manager.get_experimental_records():
            feats = self.extract_material_features(rec)
            self.db_manager.upsert_material_features(
                material_id=rec["material_id"],
                composition=rec["composition"],
                structure=rec["structure"],
                data_type="experimental",
                source_id=rec["material_id"],
                features=feats,
            )
            count += 1
        return count
