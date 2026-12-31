"""Optional heavy HPC calculation backends (lazy-imported only in real mode).

Keeping DeepMD / Phonopy / Pymatgen execution logic isolated here prevents
dependency conflicts and heavy import overhead in lightweight local environments,
while preserving full real-HPC execution when `CHEM_AGENT_MODE=real`.
"""

__all__ = ["deepmd_hpc"]
