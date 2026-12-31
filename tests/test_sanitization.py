"""Automated sanitization audit ensuring no secrets, private data, or local paths exist."""

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

_FORBIDDEN_FILES = {
    ".env",
    "chemistry_knowledge.db",
    "nickel_alloys_experimental.csv",
    "vasp_computational.json",
    "surface_data.csv",
    "synthesis_data.csv",
    "materials_database.json",
}

_FORBIDDEN_PATTERNS = [
    (re.compile(r"sk-[A-Za-z0-9]{12,}"), "Possible API key"),
    (re.compile(r"ghp_[A-Za-z0-9]{20,}"), "Possible GitHub token"),
    (re.compile(r"C:\\Users\\", re.IGNORECASE), "Local Windows user path"),
    (re.compile(r"/home/[A-Za-z0-9_-]+/"), "Local Linux home path"),
    (re.compile(r"Tianhe", re.IGNORECASE), "Legacy HPC cluster name"),
    (re.compile(r"BOHRIUM", re.IGNORECASE), "Legacy cloud credential reference"),
    (re.compile(r"张博士|李教授|王研究员|刘博士|材料科学研究院"), "Legacy sample researcher/institution name"),
    (re.compile(r"@tju\.edu\.cn", re.IGNORECASE), "Personal email address"),
]


def test_repository_is_completely_sanitized():
    self_path = Path(__file__).resolve()
    violations = []

    for path in REPO_ROOT.rglob("*"):
        if ".git" in path.parts or "__pycache__" in path.parts or ".pytest_cache" in path.parts:
            continue
        if path.is_file():
            if path.name in _FORBIDDEN_FILES or path.suffix in (".db", ".sqlite", ".sqlite3"):
                violations.append(f"Forbidden file present: {path.relative_to(REPO_ROOT)}")
                continue
            if path.resolve() == self_path:
                continue
            if path.suffix in (".png", ".jpg", ".jpeg", ".gif", ".bin", ".pyc"):
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for regex, label in _FORBIDDEN_PATTERNS:
                if regex.search(text):
                    violations.append(f"{label} in {path.relative_to(REPO_ROOT)}")

    assert not violations, "Sanitization audit failed:\n" + "\n".join(violations)
