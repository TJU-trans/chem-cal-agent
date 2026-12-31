"""Shared Pydantic contracts, physical constants, and validation helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import numpy as np
from pydantic import BaseModel, Field

ToolStatus = Literal["ok", "submitted", "invalid_input", "failed_convergence", "error"]
SystemType = Literal["bulk", "slab", "molecule"]
EnergyUnit = Literal["eV", "kJ/mol", "kcal/mol", "Ha"]

# Physical conversion constants (exact/standard CODATA values)
EV_TO_KJ_MOL = 96.48533212
EV_TO_KCAL_MOL = 23.06054783
HA_TO_EV = 27.211386245988
HA_TO_KCAL_MOL = 627.5094740631
EV_A3_TO_GPA = 160.21766208
THZ_TO_K = 47.9924
KB_EV_PER_K = 8.617333262e-5


class BaseToolResponse(BaseModel):
    """Unified base contract returned by every MCP tool (JSON-serializable)."""

    status: ToolStatus = "ok"
    mode: str = "real"
    message: str = ""
    error_code: Optional[str] = None
    fix_hint: Optional[str] = None
    data: Dict[str, Any] = Field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump(exclude_none=True)


def ok_response(message: str = "Success", mode: str = "real", **fields: Any) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"status": "ok", "mode": mode, "message": message}
    payload.update(_json_safe(fields))
    return payload


def submitted_response(message: str, mode: str = "real", **fields: Any) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"status": "submitted", "mode": mode, "message": message}
    payload.update(_json_safe(fields))
    return payload


def invalid_input_response(
    error_code: str,
    message: str,
    fix_hint: str,
    mode: str = "real",
    **fields: Any,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "status": "invalid_input",
        "mode": mode,
        "error_code": error_code,
        "message": message,
        "fix_hint": fix_hint,
    }
    payload.update(_json_safe(fields))
    return payload


def failed_convergence_response(
    error_code: str,
    message: str,
    fix_hint: str,
    mode: str = "real",
    **fields: Any,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "status": "failed_convergence",
        "mode": mode,
        "error_code": error_code,
        "message": message,
        "fix_hint": fix_hint,
    }
    payload.update(_json_safe(fields))
    return payload


def error_response(
    error_code: str,
    message: str,
    mode: str = "real",
    fix_hint: Optional[str] = None,
    **fields: Any,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "status": "error",
        "mode": mode,
        "error_code": error_code,
        "message": message,
    }
    if fix_hint:
        payload["fix_hint"] = fix_hint
    payload.update(_json_safe(fields))
    return payload


def _json_safe(obj: Any) -> Any:
    """Recursively coerce numpy scalars, arrays, and Paths into JSON-safe types."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def energy_to_ev(value: float, unit: str) -> float:
    """Convert energy from eV, Ha, kJ/mol, or kcal/mol into eV."""
    u = unit.strip().lower()
    if u == "ev":
        return float(value)
    if u == "ha":
        return float(value) * HA_TO_EV
    if u == "kj/mol":
        return float(value) / EV_TO_KJ_MOL
    if u == "kcal/mol":
        return float(value) / EV_TO_KCAL_MOL
    raise ValueError(f"Unsupported energy unit: {unit!r}. Use eV, Ha, kJ/mol, or kcal/mol.")


def convert_energy_from_ev(value_ev: float, target_unit: str) -> float:
    """Convert energy in eV into target unit."""
    u = target_unit.strip().lower()
    if u == "ev":
        return float(value_ev)
    if u == "ha":
        return float(value_ev) / HA_TO_EV
    if u == "kj/mol":
        return float(value_ev) * EV_TO_KJ_MOL
    if u == "kcal/mol":
        return float(value_ev) * EV_TO_KCAL_MOL
    raise ValueError(f"Unsupported energy unit: {target_unit!r}.")


def check_min_interatomic_distance(atoms: Any, threshold_angstrom: float = 0.4) -> Optional[str]:
    """Return an error description if any two atoms are closer than threshold_angstrom."""
    n = len(atoms)
    if n < 2:
        return None
    dists = atoms.get_all_distances(mic=bool(atoms.pbc.any()))
    np.fill_diagonal(dists, np.inf)
    min_dist = float(np.min(dists))
    if min_dist < threshold_angstrom:
        idx = np.unravel_index(int(np.argmin(dists)), dists.shape)
        return (
            f"Atoms {idx[0]} and {idx[1]} are only {min_dist:.3f} A apart "
            f"(minimum allowed: {threshold_angstrom:.2f} A)."
        )
    return None


def ensure_parent_dir(file_path: str | Path) -> Path:
    """Ensure parent directory exists and return resolved Path."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def resolve_existing_file(path_str: str) -> Optional[Path]:
    """Return Path if it exists as a file, else None."""
    p = Path(path_str)
    return p if p.is_file() else None


def format_tool_summary(result: Dict[str, Any]) -> str:
    """Short human-readable line summarizing a tool response."""
    status = result.get("status", "unknown")
    mode = result.get("mode", "unknown")
    msg = result.get("message", "")
    return f"[{status} | mode={mode}] {msg}"


def validate_relaxation_parameters(system_type: str, isif: int) -> Optional[Dict[str, Any]]:
    """Guardrail: prevent cell relaxation (ISIF=3/4/5/6/7) on slab/molecule systems."""
    st = system_type.strip().lower()
    if st not in ("bulk", "slab", "molecule"):
        return invalid_input_response(
            "INVALID_SYSTEM_TYPE",
            f"Unsupported system_type={system_type!r}.",
            "Use one of: 'bulk', 'slab', 'molecule'.",
        )
    if st == "slab" and isif != 2:
        return invalid_input_response(
            "UNSAFE_SLAB_ISIF",
            f"ISIF={isif} is unsafe for slab systems because cell relaxation can collapse the vacuum layer.",
            "Set isif=2 to relax only atomic positions while keeping the slab lattice and vacuum fixed.",
        )
    if st == "molecule" and isif != 2:
        return invalid_input_response(
            "UNSAFE_MOLECULE_ISIF",
            f"ISIF={isif} is unsafe for isolated molecules in a box.",
            "Set isif=2 to relax only atomic positions inside the fixed simulation box.",
        )
    return None


def validate_indices(indices: List[int], n_atoms: int) -> Optional[Dict[str, Any]]:
    """Validate 0-based atom indices against structure size."""
    if not indices:
        return invalid_input_response(
            "EMPTY_INDICES",
            "Atom index list must not be empty.",
            "Provide at least one 0-based integer index.",
        )
    bad = [i for i in indices if i < 0 or i >= n_atoms]
    if bad:
        return invalid_input_response(
            "INDEX_OUT_OF_RANGE",
            f"Atom indices {bad} are out of range for structure with {n_atoms} atoms.",
            f"Use 0-based indices in [0, {n_atoms - 1}].",
        )
    return None
