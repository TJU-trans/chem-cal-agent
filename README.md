# chem-cal-agent

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)

A general-purpose, **dual-mode (`mock` / `replay` + `real` HPC)** Model Context Protocol (MCP) agent toolkit for computational chemistry and materials science.

> **Data & Privacy Statement:** This public repository contains **only general-purpose framework code** and one standard textbook unit cell of pure brucite-type $\beta\text{-Ni(OH)}_2$ (`data/structures/NiOH2_beta.cif`). No unpublished experimental datasets, proprietary calculation logs, credentials, or personal/institutional identifiers are included.

---

## Architecture

```mermaid
flowchart TD
    User["User / Agent Request"] --> Agent["chem_cal_agent.agent (Offline Demo / Google ADK)"]
    Agent <-->|"MCP (v2 / v1 / DP-Agent)"| Server["chem_cal_agent.server (47 JSON-native tools)"]

    subgraph Tools["Domain Tool Modules"]
        T1["structures (12 ASE tools)"]
        T2["defects (6 thermodynamics tools)"]
        T3["atomistic (9 dual-mode DP/MD/NEB tools)"]
        T4["vasp (10 dual-mode async SLURM + analysis tools)"]
        T5["knowledge (10 DB/recommender/ML tools)"]
    end

    Server --> Tools
    T4 --> Replay["ReplayCache (SHA-256 record/replay)"]
    T4 --> Guard["Physics Guardrails & Hard Convergence Gate"]
    T5 --> KB["SQLite KB + DataInput + Recommender + ASE/sklearn ML"]
```

### Key Engineering Improvements
- **100% JSON-native MCP tool contracts**: Removed unserializable `pymatgen.Structure` / `Kpoints` objects from tool signatures; every response uses a uniform JSON-safe `{status, mode, message, ...}` contract.
- **Proper async VASP lifecycle**: Split into `vasp_submit_job` → `vasp_check_job_status` → `vasp_parse_results` with a single consistent working directory (`{work_dir}/{calculation_id}/{subdir}`).
- **Deterministic physics guardrails**: Blocks unsafe `ISIF != 2` and `kz != 1` settings on `slab` systems (preventing vacuum collapse) and enforces `Gamma-only` defaults for isolated molecules.
- **Hard convergence gate**: Missing, corrupted, or unconverged `OUTCAR` files return `status="failed_convergence"` and `final_energy_ev=None` (never silent `0.0 eV` + `"success"`).
- **Fixed data & ML pipeline**: Fixed SQLite schema comments (`#` → `--`), honored CSV/JSON column mapping arguments, and replaced placeholder string-length features with real ASE-backed elemental/stoichiometric descriptors.
- **SDK-compatible MCP server**: Automatically adapts to `mcp` v2 (`MCPServer`), `mcp` v1 (`FastMCP`), or optional `dp-agent` (`CalculationMCPServer`).

---

## Quick Start

### 1. Install (Lightweight Core — Runs Out-of-the-Box)

```bash
pip install -r requirements.txt
pip install -e . --no-deps
```

Optional HPC / AI stacks (for real VASP/DeePMD/ADK execution):

```bash
pip install -e ".[vasp,deepmd,adk,excel,dev]"
```

### 2. Run the Offline End-to-End Demo (No API Key / No Cluster Required)

Uses pure `data/structures/NiOH2_beta.cif` in `mock` mode to run the full pipeline (supercell → (001) slab → OH adsorbate → parameter recommendation → async VASP mock submit/status/parse → adsorption energy → work function plot → knowledge base update):

```bash
python -m chem_cal_agent.agent --demo
```

Add `--cleanup` to remove temporary `work/demo` outputs afterwards.

### 3. Start the MCP Server

```bash
# Mock mode (default, safe for local dev & demos)
python -m chem_cal_agent.server --mode mock --transport sse --host 127.0.0.1 --port 50002

# Real HPC mode (requires VASP/SLURM & cluster submit.sh)
python -m chem_cal_agent.server --mode real --transport sse --host 127.0.0.1 --port 50002
```

Configure optional variables by copying `.env.example` to `.env` (never commit `.env`).

### 4. Run Tests & Sanitization Audit

```bash
pytest -v
```

---

## Execution Modes

| Mode | Purpose | External Requirements |
| :--- | :--- | :--- |
| `mock` | Local development, CI, and instant demos | None (pure core Python + ASE) |
| `replay` | Zero-cost prompt/flow regression via `ReplayCache` | Pre-recorded cache JSON |
| `real` | Production HPC execution (`sbatch`/`squeue`, VASP, DeePMD) | Cluster + optional extras |

---

## Project Layout

```text
chem-cal-agent/
├── data/structures/NiOH2_beta.cif   # Pure standard brucite-type beta-Ni(OH)2 unit cell
├── skills/                          # Structured SOP Skill definitions (SKILL.md)
│   ├── surface_adsorption/SKILL.md
│   └── structure_defect/SKILL.md
├── src/chem_cal_agent/
│   ├── config.py                    # Mode & runtime configuration
│   ├── schemas.py                   # Unified responses, unit conversion & guardrails
│   ├── replay.py                    # SHA-256 Record/Replay cache
│   ├── server.py                    # MCP v2 / v1 / DP-Agent compatible server
│   ├── agent.py                     # Offline demo + optional Google ADK agent
│   ├── knowledge/                   # SQLite DB, ingestion, recommender, ASE/sklearn ML
│   ├── backends/
│   │   └── deepmd_hpc.py            # Isolated real-mode DeepMD/Phonopy/MD/Elastic/NEB backend
│   └── tools/                       # 47 MCP tools across 5 domain modules
└── tests/                           # Functional, dual-mode, MCP contract & sanitization tests
```

---

## Related Publication

If this repository helps your research or workflow design, please cite the related study:

> Pengwei Zhao, Yefan Zhang, Bin Chen, Weipeng Zhao, Zhuo Chen, Linjie Guan, Shengzhenzhi Sun, Shuya Zhang, Yang Li, Wenchao Peng, Qicheng Zhang, and Xiaobin Fan. *AI-Agent-Guided Design of Dual-Scale Modulated Nickel-Based Catalyst with Built-In Electric Field for Enhanced Biomass Electrooxidation.* **ACS Nano**, 2026, 20(13), 10640–10650. DOI: [10.1021/acsnano.6c00124](https://doi.org/10.1021/acsnano.6c00124).

## License

MIT License — see [LICENSE](LICENSE).
