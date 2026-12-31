"""Domain tool modules for chem-cal-agent (all JSON-native MCP contracts)."""

from . import atomistic, defects, knowledge, structures, vasp

ALL_TOOL_FUNCTIONS = [
    # Structure modeling (12)
    structures.make_supercell_structure,
    structures.build_bulk_structure,
    structures.build_molecule_structure,
    structures.build_surface_slab,
    structures.build_surface_adsorbate,
    structures.build_surface_interface,
    structures.replace_atom,
    structures.replace_atoms_multiple,
    structures.create_vacancy,
    structures.create_vacancy_by_element,
    structures.create_vacancies_multiple,
    structures.create_surface_vacancy,
    # Thermodynamics & defect formation energy (6)
    defects.calculate_compound_formation_energy,
    defects.calculate_vacancy_formation_energy,
    defects.calculate_substitution_formation_energy,
    defects.calculate_interstitial_formation_energy,
    defects.calculate_defect_concentration,
    defects.calculate_defect_formation_energy_full,
    # Atomistic / ML potentials / MD / NEB (9)
    atomistic.optimize_crystal_structure,
    atomistic.calculate_phonon,
    atomistic.run_molecular_dynamics,
    atomistic.calculate_msd,
    atomistic.analyze_hydrogen_bonds,
    atomistic.calculate_rdf,
    atomistic.plot_rdf,
    atomistic.calculate_elastic_constants,
    atomistic.run_neb,
    # VASP dual-mode async + high-level workflows (10)
    vasp.vasp_submit_job,
    vasp.vasp_check_job_status,
    vasp.vasp_parse_results,
    vasp.vasp_structure_optimization,
    vasp.vasp_scf_calculation,
    vasp.vasp_aimd_simulation,
    vasp.vasp_dos_calculation,
    vasp.extract_work_function,
    vasp.plot_work_functions,
    vasp.calculate_adsorption_energy,
    # Knowledge base & ML (10)
    knowledge.import_experimental_data,
    knowledge.import_computational_results,
    knowledge.train_property_prediction_model,
    knowledge.predict_material_property,
    knowledge.recommend_calculation_parameters,
    knowledge.discover_material_knowledge,
    knowledge.search_similar_materials,
    knowledge.recommend_materials_for_properties,
    knowledge.update_knowledge_base,
    knowledge.get_material_data_quality,
]

__all__ = [
    "structures",
    "defects",
    "atomistic",
    "vasp",
    "knowledge",
    "ALL_TOOL_FUNCTIONS",
]
