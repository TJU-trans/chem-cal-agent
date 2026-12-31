"""Rule- and history-driven VASP parameter recommender with physics guardrails."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List

from .database import DatabaseManager
from .learning import ChemistryLearningSystem, parse_formula_elements

_TRANSITION_METALS = {
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
}
_LIGHT_NONMETALS = {"H", "B", "C", "N", "O", "F"}


@dataclass
class ParameterRecommendation:
    parameter_name: str
    recommended_value: Any
    confidence: float
    reasoning: str
    source: str = "rule"


@dataclass
class CalculationRecommendation:
    material_type: str
    system_type: str
    calculation_type: str
    accuracy_level: str
    parameters: Dict[str, ParameterRecommendation]
    estimated_cost: str
    estimated_accuracy: str
    convergence_probability: float
    warnings: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "material_type": self.material_type,
            "system_type": self.system_type,
            "calculation_type": self.calculation_type,
            "accuracy_level": self.accuracy_level,
            "parameters": {k: asdict(v) for k, v in self.parameters.items()},
            "estimated_cost": self.estimated_cost,
            "estimated_accuracy": self.estimated_accuracy,
            "convergence_probability": round(self.convergence_probability, 3),
            "warnings": self.warnings,
        }


class IntelligentParameterRecommender:
    """Recommend VASP parameters safely across bulk, slab, and molecule systems."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        learning_system: ChemistryLearningSystem,
    ) -> None:
        self.db_manager = db_manager
        self.learning_system = learning_system

    @staticmethod
    def _analyze_material_type(composition: str) -> str:
        elements = set(parse_formula_elements(composition).keys())
        if not elements:
            return "unknown"
        has_tm = bool(elements & _TRANSITION_METALS)
        has_o_or_h = bool(elements & {"O", "OH", "H", "S", "N"})
        if has_tm and has_o_or_h:
            return "oxide_hydroxide"
        if has_tm:
            return "metal"
        if elements <= _LIGHT_NONMETALS:
            return "molecular_nonmetal"
        return "semiconductor_or_insulator"

    def _get_similar_calculations(self, composition: str, calculation_type: str) -> List[Dict[str, Any]]:
        target_el = set(parse_formula_elements(composition).keys())
        matches: List[Dict[str, Any]] = []
        for rec in self.db_manager.get_computational_records():
            if rec.get("validation_status") != "validated":
                continue
            if calculation_type.lower() not in rec.get("calculation_type", "").lower():
                continue
            mat_el = set(parse_formula_elements(rec.get("material_id", "")).keys())
            if target_el and (target_el & mat_el):
                matches.append(rec)
        return matches

    def recommend_vasp_parameters(
        self,
        material_info: Dict[str, Any],
        calculation_type: str = "optimization",
        accuracy_level: str = "standard",
        system_type: str = "bulk",
    ) -> CalculationRecommendation:
        composition = str(material_info.get("composition", ""))
        mat_type = self._analyze_material_type(composition)
        st = system_type.strip().lower()
        if st not in ("bulk", "slab", "molecule"):
            st = "bulk"
        acc = accuracy_level.strip().lower()
        if acc not in ("fast", "standard", "high"):
            acc = "standard"

        warnings: List[str] = []
        params: Dict[str, ParameterRecommendation] = {}
        elements = set(parse_formula_elements(composition).keys())

        # ENCUT
        base_encut = {"fast": 400, "standard": 520, "high": 600}[acc]
        if mat_type == "oxide_hydroxide" and base_encut < 500:
            base_encut = 500
        hist = self._get_similar_calculations(composition, calculation_type)
        hist_encuts = [
            float(h["input_parameters"]["ENCUT"])
            for h in hist
            if isinstance(h.get("input_parameters", {}).get("ENCUT"), (int, float))
        ]
        if hist_encuts:
            rec_encut = round(sum(hist_encuts) / len(hist_encuts), 0)
            params["ENCUT"] = ParameterRecommendation(
                "ENCUT", rec_encut, 0.9, f"Averaged from {len(hist_encuts)} validated similar calculations.", "history"
            )
        else:
            params["ENCUT"] = ParameterRecommendation(
                "ENCUT", float(base_encut), 0.82, f"Rule for material_type={mat_type}, accuracy={acc}."
            )

        # EDIFF
        ediff_map = {"fast": 1e-4, "standard": 1e-6, "high": 1e-7}
        params["EDIFF"] = ParameterRecommendation(
            "EDIFF", ediff_map[acc], 0.88, f"Electronic convergence criterion for {acc} accuracy."
        )

        # ISMEAR / SIGMA
        if mat_type == "metal":
            params["ISMEAR"] = ParameterRecommendation("ISMEAR", 1, 0.86, "Methfessel-Paxton smearing for metals.")
            params["SIGMA"] = ParameterRecommendation("SIGMA", 0.2, 0.84, "Standard metallic smearing width (eV).")
        else:
            params["ISMEAR"] = ParameterRecommendation(
                "ISMEAR", 0, 0.88, "Gaussian smearing avoids unphysical occupations in semiconductors/molecules."
            )
            params["SIGMA"] = ParameterRecommendation("SIGMA", 0.05, 0.86, "Conservative Gaussian smearing width (eV).")

        # Spin polarization for transition metals / open-shell oxides
        if elements & _TRANSITION_METALS:
            params["ISPIN"] = ParameterRecommendation(
                "ISPIN", 2, 0.9, "Enable spin-polarized DFT for transition-metal systems."
            )
        else:
            params["ISPIN"] = ParameterRecommendation("ISPIN", 1, 0.78, "Closed-shell non-magnetic default.")

        # K-point mesh guardrail by system_type
        if st == "molecule":
            params["KPOINTS"] = ParameterRecommendation(
                "KPOINTS", [1, 1, 1], 0.96, "Isolated molecules in vacuum must use Gamma-only (1x1x1)."
            )
        elif st == "slab":
            kxy = {"fast": 2, "standard": 4, "high": 6}[acc]
            params["KPOINTS"] = ParameterRecommendation(
                "KPOINTS", [kxy, kxy, 1], 0.94, "Surface slabs must use 1 k-point along the vacuum direction (z)."
            )
            params["IDIPOL"] = ParameterRecommendation(
                "IDIPOL", 3, 0.85, "Recommended dipole correction direction for asymmetric slabs."
            )
            params["LDIPOL"] = ParameterRecommendation(
                "LDIPOL", True, 0.82, "Turn on dipole correction for work-function/adsorption slabs."
            )
        else:
            density = {"fast": 15, "standard": 25, "high": 40}[acc]
            params["KPOINTS_DENSITY"] = ParameterRecommendation(
                "KPOINTS_DENSITY", density, 0.84, f"Automatic bulk k-point density for {acc} accuracy."
            )

        # Ionic relaxation parameters & slab ISIF safety guardrail
        ctype = calculation_type.lower()
        if any(k in ctype for k in ("opt", "relax")):
            params["NSW"] = ParameterRecommendation("NSW", 120 if acc != "fast" else 60, 0.82, "Max ionic steps.")
            params["IBRION"] = ParameterRecommendation("IBRION", 2, 0.88, "Conjugate-gradient ionic relaxation.")
            if st in ("slab", "molecule"):
                params["ISIF"] = ParameterRecommendation(
                    "ISIF",
                    2,
                    0.98,
                    f"CRITICAL: {st} systems must keep cell shape/volume fixed (ISIF=2) to preserve vacuum.",
                )
                warnings.append("Using ISIF=2 to prevent collapsing the vacuum layer.")
            else:
                params["ISIF"] = ParameterRecommendation(
                    "ISIF", 3, 0.88, "Bulk optimization relaxes both atomic coordinates and cell."
                )
        else:
            params["NSW"] = ParameterRecommendation("NSW", 0, 0.95, "Static single-point/electronic calculation.")
            params["IBRION"] = ParameterRecommendation("IBRION", -1, 0.95, "No ionic movement for static calculation.")

        # Optional DFT+U hint for 3d transition-metal oxides/hydroxides
        if mat_type == "oxide_hydroxide":
            warnings.append(
                "Transition-metal oxide/hydroxide detected: consider evaluating DFT+U (LDAU=True) and dispersion (IVDW=11/12)."
            )

        cost_map = {"fast": "low", "standard": "medium", "high": "high"}
        acc_desc = {
            "fast": "screening (~10 meV/atom)",
            "standard": "production DFT (~1-5 meV/atom)",
            "high": "high-precision converged DFT (<1 meV/atom)",
        }
        conv_prob = 0.88 if mat_type in ("metal", "molecular_nonmetal") else 0.78
        if st == "slab":
            conv_prob -= 0.03

        return CalculationRecommendation(
            material_type=mat_type,
            system_type=st,
            calculation_type=calculation_type,
            accuracy_level=acc,
            parameters=params,
            estimated_cost=cost_map[acc],
            estimated_accuracy=acc_desc[acc],
            convergence_probability=max(0.5, conv_prob),
            warnings=warnings,
        )
