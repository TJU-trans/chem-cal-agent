"""ASE-based structure building, surface construction, doping, and vacancy tools."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
from ase.build import add_adsorbate, bulk, make_supercell, molecule, stack, surface
from ase.data import atomic_numbers
from ase.io import read, write

from ..schemas import (
    check_min_interatomic_distance,
    ensure_parent_dir,
    error_response,
    invalid_input_response,
    ok_response,
    resolve_existing_file,
    validate_indices,
)


def _fractional_to_cartesian_2d(atoms: Any, frac_xy: List[float]) -> tuple[float, float]:
    cell = atoms.get_cell()
    vec = frac_xy[0] * cell[0] + frac_xy[1] * cell[1]
    return float(vec[0]), float(vec[1])


def _read_atoms_checked(structure_path: str) -> tuple[Optional[Any], Optional[Dict[str, Any]]]:
    path = resolve_existing_file(structure_path)
    if path is None:
        return None, invalid_input_response(
            "FILE_NOT_FOUND",
            f"Structure file not found: {structure_path}",
            "Provide an existing CIF, POSCAR, XYZ, or other ASE-readable structure path.",
        )
    try:
        atoms = read(str(path))
        return atoms, None
    except Exception as exc:
        return None, error_response("STRUCTURE_READ_FAILED", f"Failed to read '{structure_path}': {exc}")


def make_supercell_structure(
    structure_path: str,
    supercell_matrix: List[int],
    output_file: str = "work/supercell.cif",
) -> Dict[str, Any]:
    """Generate a supercell from an existing structure file.

    Args:
        structure_path: Path to input structure file (CIF, POSCAR, etc.).
        supercell_matrix: Either [nx, ny, nz] repetition factors or 9 integers (3x3 row-major matrix).
        output_file: Output CIF path.
    """
    atoms, err = _read_atoms_checked(structure_path)
    if err:
        return err

    if len(supercell_matrix) == 3:
        if any(n < 1 for n in supercell_matrix):
            return invalid_input_response(
                "INVALID_SUPERCELL",
                f"Supercell repetition factors must be >= 1, got {supercell_matrix}.",
                "Use positive integers such as [2, 2, 1].",
            )
        mat = np.diag(supercell_matrix)
    elif len(supercell_matrix) == 9:
        mat = np.array(supercell_matrix, dtype=int).reshape(3, 3)
        if abs(round(float(np.linalg.det(mat)))) < 1:
            return invalid_input_response(
                "SINGULAR_SUPERCELL_MATRIX",
                "3x3 supercell matrix has zero determinant.",
                "Provide a non-singular integer transformation matrix.",
            )
    else:
        return invalid_input_response(
            "INVALID_SUPERCELL_SHAPE",
            f"Expected 3 or 9 integers for supercell_matrix, got {len(supercell_matrix)}.",
            "Pass [nx, ny, nz] or a flattened 3x3 integer matrix.",
        )

    sc = make_supercell(atoms, mat)
    out = ensure_parent_dir(output_file)
    write(str(out), sc)
    return ok_response(
        f"Supercell created with {len(sc)} atoms.",
        structure_file=str(out),
        formula=sc.get_chemical_formula(),
        n_atoms=len(sc),
        cell_lengths=[round(float(x), 4) for x in sc.cell.lengths()],
    )


def build_bulk_structure(
    material: str,
    crystal_structure: Optional[str] = None,
    a: Optional[float] = None,
    b: Optional[float] = None,
    c: Optional[float] = None,
    cubic: bool = True,
    output_file: str = "work/bulk.cif",
) -> Dict[str, Any]:
    """Build a bulk crystal structure using ASE.

    Args:
        material: Chemical formula or element symbol (e.g., 'Ni', 'Fe', 'Cu', 'TiO2').
        crystal_structure: Optional crystal type ('fcc', 'bcc', 'hcp', 'diamond', 'rocksalt', 'zincblende').
        a: Optional lattice parameter a (Angstrom).
        b: Optional lattice parameter b (Angstrom).
        c: Optional lattice parameter c (Angstrom).
        cubic: Whether to generate a conventional cubic cell when supported.
        output_file: Output CIF path.
    """
    try:
        kwargs: Dict[str, Any] = {"cubic": cubic}
        if crystal_structure:
            kwargs["crystalstructure"] = crystal_structure
        if a is not None:
            kwargs["a"] = a
        if b is not None:
            kwargs["b"] = b
        if c is not None:
            kwargs["c"] = c
        atoms = bulk(material, **kwargs)
    except Exception as exc:
        return invalid_input_response(
            "BULK_BUILD_FAILED",
            f"Could not build bulk structure for '{material}': {exc}",
            "Check element symbol and crystal_structure/lattice parameters.",
        )

    out = ensure_parent_dir(output_file)
    write(str(out), atoms)
    return ok_response(
        f"Built bulk {atoms.get_chemical_formula()} ({len(atoms)} atoms).",
        structure_file=str(out),
        formula=atoms.get_chemical_formula(),
        n_atoms=len(atoms),
        cell_lengths=[round(float(x), 4) for x in atoms.cell.lengths()],
    )


def build_molecule_structure(
    molecule_name: str,
    box_size: float = 15.0,
    output_file: str = "work/molecule.xyz",
) -> Dict[str, Any]:
    """Build an isolated molecule structure using ASE's built-in g2 collection.

    Args:
        molecule_name: Molecule name supported by ASE (e.g., 'H2O', 'CO', 'OH', 'CH4', 'O2').
        box_size: Optional cubic vacuum box length (Angstrom) if saving periodic formats.
        output_file: Output file path (XYZ, CIF, POSCAR, etc.).
    """
    if box_size <= 0:
        return invalid_input_response(
            "INVALID_BOX_SIZE",
            f"box_size must be positive, got {box_size}.",
            "Use a value such as 15.0 Angstrom.",
        )
    try:
        mol = molecule(molecule_name)
    except Exception as exc:
        return invalid_input_response(
            "UNKNOWN_MOLECULE",
            f"Molecule '{molecule_name}' not found in ASE g2 database: {exc}",
            "Try common names like 'H2O', 'CO', 'CO2', 'OH', 'NH3', 'O2', 'H2', 'CH4'.",
        )

    if output_file.lower().endswith((".cif", ".vasp", "poscar")):
        mol.set_cell([box_size, box_size, box_size])
        mol.center()
        mol.set_pbc(True)

    out = ensure_parent_dir(output_file)
    write(str(out), mol)
    return ok_response(
        f"Built molecule {molecule_name} ({len(mol)} atoms).",
        structure_file=str(out),
        formula=mol.get_chemical_formula(),
        n_atoms=len(mol),
    )


def build_surface_slab(
    material_path: str,
    miller_index: List[int],
    layers: int = 3,
    vacuum: float = 15.0,
    output_file: str = "work/surface_slab.cif",
) -> Dict[str, Any]:
    """Build a surface slab model from a bulk structure file.

    Args:
        material_path: Path to input bulk structure file.
        miller_index: Miller indices [h, k, l] (3 integers, not all zero).
        layers: Number of atomic layers (>= 1).
        vacuum: Total vacuum thickness added along z (Angstrom, >= 0).
        output_file: Output CIF path.
    """
    atoms, err = _read_atoms_checked(material_path)
    if err:
        return err
    if len(miller_index) != 3 or all(m == 0 for m in miller_index):
        return invalid_input_response(
            "INVALID_MILLER_INDEX",
            f"Invalid Miller index: {miller_index}.",
            "Provide 3 integers not all zero, e.g., [0, 0, 1] or [1, 1, 1].",
        )
    if layers < 1:
        return invalid_input_response(
            "INVALID_LAYERS",
            f"layers must be >= 1, got {layers}.",
            "Specify a positive integer number of slab layers.",
        )
    if vacuum < 0:
        return invalid_input_response(
            "INVALID_VACUUM",
            f"vacuum must be >= 0 Angstrom, got {vacuum}.",
            "Use a typical vacuum thickness such as 15.0 Angstrom.",
        )

    slab = surface(atoms, tuple(miller_index), layers=layers, vacuum=vacuum / 2.0)
    slab.set_pbc([True, True, True])
    out = ensure_parent_dir(output_file)
    write(str(out), slab)
    return ok_response(
        f"Built ({''.join(map(str, miller_index))}) slab with {len(slab)} atoms.",
        structure_file=str(out),
        formula=slab.get_chemical_formula(),
        n_atoms=len(slab),
        vacuum_angstrom=vacuum,
        cell_lengths=[round(float(x), 4) for x in slab.cell.lengths()],
        recommended_isif=2,
    )


def build_surface_adsorbate(
    surface_path: str,
    adsorbate_path: str,
    shift: Optional[List[float]] = None,
    site: Optional[str] = None,
    height: float = 2.0,
    output_file: str = "work/structure_adsorbate.cif",
) -> Dict[str, Any]:
    """Place an adsorbate molecule onto a surface slab.

    Fixes legacy contract mismatch where shift=None previously raised ValueError.

    Args:
        surface_path: Path to existing slab structure file.
        adsorbate_path: Path to existing adsorbate molecule structure file.
        shift: Optional fractional [x, y] coordinates in the surface cell. If None and site is None,
            defaults to the cell center [0.5, 0.5].
        site: Optional ASE keyword adsorption site (e.g., 'ontop', 'fcc', 'hcp', 'bridge').
        height: Vertical height above the topmost surface atom (Angstrom, > 0).
        output_file: Output CIF path.
    """
    slab, err = _read_atoms_checked(surface_path)
    if err:
        return err
    ads, err = _read_atoms_checked(adsorbate_path)
    if err:
        return err
    if height <= 0:
        return invalid_input_response(
            "INVALID_HEIGHT",
            f"Adsorbate height must be > 0 Angstrom, got {height}.",
            "Use a physically reasonable height such as 1.8 to 2.5 Angstrom.",
        )

    if site is not None:
        pos: Any = site
        placement_desc = f"site={site!r}"
    elif shift is None:
        pos = _fractional_to_cartesian_2d(slab, [0.5, 0.5])
        placement_desc = "center=[0.5, 0.5]"
    elif len(shift) == 2:
        pos = _fractional_to_cartesian_2d(slab, shift)
        placement_desc = f"fractional_shift={shift}"
    else:
        return invalid_input_response(
            "INVALID_SHIFT",
            f"shift must be None or [x, y], got {shift}.",
            "Pass null for cell center or two fractional coordinates such as [0.5, 0.5].",
        )

    try:
        add_adsorbate(slab, ads, height=height, position=pos)
    except Exception as exc:
        return invalid_input_response(
            "ADD_ADSORBATE_FAILED",
            f"Failed to place adsorbate ({placement_desc}): {exc}",
            "Try fractional shift=[0.5, 0.5] when keyword sites are unsupported by this slab.",
        )

    dist_err = check_min_interatomic_distance(slab, threshold_angstrom=0.4)
    if dist_err:
        return invalid_input_response(
            "ATOM_OVERLAP",
            dist_err,
            "Increase adsorbate height or adjust the lateral shift.",
        )

    out = ensure_parent_dir(output_file)
    write(str(out), slab)
    return ok_response(
        f"Added adsorbate ({placement_desc}, height={height} A).",
        structure_file=str(out),
        formula=slab.get_chemical_formula(),
        n_atoms=len(slab),
        placement=placement_desc,
    )


def build_surface_interface(
    material1_path: str,
    material2_path: str,
    stack_axis: int = 2,
    interface_distance: float = 2.2,
    max_strain: float = 0.08,
    output_file: str = "work/interface.cif",
) -> Dict[str, Any]:
    """Stack two periodic structures into an interface with lattice mismatch checking.

    Args:
        material1_path: Path to bottom/substrate structure file.
        material2_path: Path to top/overlayer structure file.
        stack_axis: Axis along which to stack (0, 1, or 2; default 2 for z).
        interface_distance: Distance between stacked layers (Angstrom).
        max_strain: Maximum allowed fractional in-plane lattice mismatch.
        output_file: Output CIF path.
    """
    m1, err = _read_atoms_checked(material1_path)
    if err:
        return err
    m2, err = _read_atoms_checked(material2_path)
    if err:
        return err
    if stack_axis not in (0, 1, 2):
        return invalid_input_response(
            "INVALID_STACK_AXIS",
            f"stack_axis must be 0, 1, or 2, got {stack_axis}.",
            "Use 2 to stack along the c/z axis.",
        )

    l1 = m1.cell.lengths()
    l2 = m2.cell.lengths()
    in_plane = [ax for ax in (0, 1, 2) if ax != stack_axis]
    mismatch = [abs(l1[ax] - l2[ax]) / max(l1[ax], 1e-8) for ax in in_plane]
    worst = float(max(mismatch))
    if worst > max_strain:
        return invalid_input_response(
            "EXCESSIVE_LATTICE_STRAIN",
            f"In-plane lattice mismatch {worst:.3f} exceeds max_strain={max_strain:.3f}.",
            "Build matching supercells first or raise max_strain if intentional.",
            mismatch=round(worst, 4),
        )

    iface = stack(m1, m2, axis=stack_axis, maxstrain=max_strain, distance=interface_distance)
    out = ensure_parent_dir(output_file)
    write(str(out), iface)
    return ok_response(
        f"Interface built along axis {stack_axis} ({len(iface)} atoms, mismatch={worst:.4f}).",
        structure_file=str(out),
        formula=iface.get_chemical_formula(),
        n_atoms=len(iface),
        mismatch=round(worst, 4),
    )


def replace_atom(
    structure_path: str,
    atom_index: int,
    new_element: str,
    output_file: str = "work/replaced.cif",
) -> Dict[str, Any]:
    """Replace a single atom by 0-based index with a new chemical element."""
    atoms, err = _read_atoms_checked(structure_path)
    if err:
        return err
    if new_element not in atomic_numbers:
        return invalid_input_response(
            "UNKNOWN_ELEMENT",
            f"Invalid chemical element symbol: {new_element!r}.",
            "Use standard IUPAC element symbols like 'Mn', 'Fe', 'Co', 'Pt'.",
        )
    idx_err = validate_indices([atom_index], len(atoms))
    if idx_err:
        return idx_err

    old_el = atoms[atom_index].symbol
    atoms[atom_index].symbol = new_element
    out = ensure_parent_dir(output_file)
    write(str(out), atoms)
    return ok_response(
        f"Replaced atom {atom_index} ({old_el} -> {new_element}).",
        structure_file=str(out),
        formula=atoms.get_chemical_formula(),
        n_atoms=len(atoms),
        replaced={"index": atom_index, "from": old_el, "to": new_element},
    )


def replace_atoms_multiple(
    structure_path: str,
    atom_indices: List[int],
    new_elements: List[str],
    output_file: str = "work/replaced_multi.cif",
) -> Dict[str, Any]:
    """Replace multiple atoms by parallel lists of 0-based indices and element symbols."""
    atoms, err = _read_atoms_checked(structure_path)
    if err:
        return err
    if len(atom_indices) != len(new_elements):
        return invalid_input_response(
            "LENGTH_MISMATCH",
            "atom_indices and new_elements must have the same length.",
            "Provide one element symbol for each atom index.",
        )
    idx_err = validate_indices(atom_indices, len(atoms))
    if idx_err:
        return idx_err
    bad_el = [el for el in new_elements if el not in atomic_numbers]
    if bad_el:
        return invalid_input_response(
            "UNKNOWN_ELEMENT",
            f"Invalid chemical element symbols: {bad_el}.",
            "Use valid IUPAC element symbols.",
        )

    changes = []
    for idx, new_el in zip(atom_indices, new_elements):
        old_el = atoms[idx].symbol
        atoms[idx].symbol = new_el
        changes.append({"index": idx, "from": old_el, "to": new_el})

    out = ensure_parent_dir(output_file)
    write(str(out), atoms)
    return ok_response(
        f"Replaced {len(changes)} atoms.",
        structure_file=str(out),
        formula=atoms.get_chemical_formula(),
        n_atoms=len(atoms),
        changes=changes,
    )


def create_vacancy(
    structure_path: str,
    atom_index: int,
    output_file: str = "work/vacancy.cif",
) -> Dict[str, Any]:
    """Create a single point vacancy by removing the atom at atom_index."""
    atoms, err = _read_atoms_checked(structure_path)
    if err:
        return err
    idx_err = validate_indices([atom_index], len(atoms))
    if idx_err:
        return idx_err

    removed = atoms[atom_index].symbol
    del atoms[atom_index]
    out = ensure_parent_dir(output_file)
    write(str(out), atoms)
    return ok_response(
        f"Removed atom {atom_index} ({removed}) to create a vacancy.",
        structure_file=str(out),
        formula=atoms.get_chemical_formula(),
        n_atoms=len(atoms),
        removed_element=removed,
    )


def create_vacancy_by_element(
    structure_path: str,
    element: str,
    occurrence: int = 1,
    output_file: str = "work/vacancy_by_element.cif",
) -> Dict[str, Any]:
    """Create a vacancy by removing the Nth (1-based) occurrence of an element."""
    atoms, err = _read_atoms_checked(structure_path)
    if err:
        return err
    matches = [i for i, a in enumerate(atoms) if a.symbol == element]
    if not matches:
        return invalid_input_response(
            "ELEMENT_NOT_FOUND",
            f"Element '{element}' does not exist in structure.",
            f"Available elements: {sorted(set(atoms.get_chemical_symbols()))}.",
        )
    if occurrence < 1 or occurrence > len(matches):
        return invalid_input_response(
            "OCCURRENCE_OUT_OF_RANGE",
            f"Requested occurrence={occurrence}, but structure has only {len(matches)} '{element}' atoms.",
            f"Use occurrence between 1 and {len(matches)}.",
        )

    target_idx = matches[occurrence - 1]
    del atoms[target_idx]
    out = ensure_parent_dir(output_file)
    write(str(out), atoms)
    return ok_response(
        f"Removed {element} (#{occurrence}, index={target_idx}).",
        structure_file=str(out),
        formula=atoms.get_chemical_formula(),
        n_atoms=len(atoms),
        removed_index=target_idx,
    )


def create_vacancies_multiple(
    structure_path: str,
    atom_indices: List[int],
    output_file: str = "work/vacancies_multi.cif",
) -> Dict[str, Any]:
    """Create multiple vacancies by removing all specified 0-based atom indices."""
    atoms, err = _read_atoms_checked(structure_path)
    if err:
        return err
    unique_idx = sorted(set(atom_indices), reverse=True)
    idx_err = validate_indices(unique_idx, len(atoms))
    if idx_err:
        return idx_err
    if len(unique_idx) >= len(atoms):
        return invalid_input_response(
            "ALL_ATOMS_REMOVED",
            "Cannot remove all atoms from the structure.",
            "Leave at least one atom in the structure.",
        )

    removed = []
    for idx in unique_idx:
        removed.append({"index": idx, "element": atoms[idx].symbol})
        del atoms[idx]

    out = ensure_parent_dir(output_file)
    write(str(out), atoms)
    return ok_response(
        f"Created {len(removed)} vacancies.",
        structure_file=str(out),
        formula=atoms.get_chemical_formula(),
        n_atoms=len(atoms),
        removed=removed,
    )


def create_surface_vacancy(
    structure_path: str,
    side: str = "top",
    element_filter: Optional[str] = None,
    output_file: str = "work/surface_vacancy.cif",
) -> Dict[str, Any]:
    """Create a vacancy on the top or bottom surface of a slab (optionally filtered by element)."""
    atoms, err = _read_atoms_checked(structure_path)
    if err:
        return err
    if side not in ("top", "bottom"):
        return invalid_input_response(
            "INVALID_SIDE",
            f"side must be 'top' or 'bottom', got {side!r}.",
            "Use 'top' for the highest-z surface atom or 'bottom' for the lowest-z atom.",
        )

    candidates = [
        i for i, a in enumerate(atoms) if (element_filter is None or a.symbol == element_filter)
    ]
    if not candidates:
        return invalid_input_response(
            "NO_CANDIDATE_ATOM",
            f"No matching atoms found for element_filter={element_filter!r}.",
            f"Available elements: {sorted(set(atoms.get_chemical_symbols()))}.",
        )

    z_coords = atoms.positions[:, 2]
    target_idx = max(candidates, key=lambda i: z_coords[i]) if side == "top" else min(candidates, key=lambda i: z_coords[i])
    removed_el = atoms[target_idx].symbol
    removed_z = float(z_coords[target_idx])
    del atoms[target_idx]

    out = ensure_parent_dir(output_file)
    write(str(out), atoms)
    return ok_response(
        f"Created {side} surface vacancy by removing {removed_el} (index={target_idx}, z={removed_z:.3f} A).",
        structure_file=str(out),
        formula=atoms.get_chemical_formula(),
        n_atoms=len(atoms),
        removed_index=target_idx,
        removed_element=removed_el,
        removed_z=round(removed_z, 4),
    )
