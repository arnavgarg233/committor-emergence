"""Layout, license and checksum checks."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from .data_manifest import build_manifest
from .paths import repository_root

TEXT_SUFFIXES = {
    ".csv",
    ".json",
    ".jsonl",
    ".md",
    ".py",
    ".sh",
    ".toml",
    ".tsv",
    ".txt",
    ".yaml",
    ".yml",
}
BINARY_ALLOWLIST = {
    "assets/overview.png",
    "results/figures/fig_carry_reset.pdf",
    "results/figures/fig_frontier.pdf",
}
FORBIDDEN_PATH_PARTS = {
    ".cache",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "checkpoints",
    "logs",
}
FORBIDDEN_SUFFIXES = {
    ".ckpt",
    ".h5",
    ".ipynb",
    ".log",
    ".npy",
    ".npz",
    ".pkl",
    ".pt",
    ".safetensors",
    ".tar",
    ".zip",
}
EXPECTED_PACKAGES = {
    "matplotlib": "3.11.0",
    "numpy": "2.5.1",
    "scipy": "1.18.0",
    "torch": "2.13.0",
}


class RepositoryCheckError(RuntimeError):
    """One or more repository checks failed."""


def _git(root: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=root, check=True, capture_output=True, text=True
    ).stdout


_IGNORED_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".idea",
    ".vscode",
    "build",
    "dist",
    "outputs",
    "runs",
    "scratch",
    "checkpoints",
    "job-logs",
}
_IGNORED_FILES = {".DS_Store", ".coverage"}


def _tracked(root: Path) -> list[str]:
    # in a git checkout use the index; in an unpacked archive walk the tree
    if (root / ".git").exists():
        return [line for line in _git(root, "ls-files").splitlines() if line]
    paths = []
    for path in root.rglob("*"):
        parts = path.relative_to(root).parts
        if not path.is_file() or _IGNORED_DIRS.intersection(parts[:-1]):
            continue
        if path.name in _IGNORED_FILES or path.suffix in {".pyc", ".tmp"}:
            continue
        paths.append("/".join(parts))
    return sorted(paths)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_structure(root: Path) -> dict[str, Any]:
    paths = _tracked(root)
    required = {
        "README.md",
        "LICENSE",
        "pyproject.toml",
        "uv.lock",
        "reproduce.sh",
        "configs/seeds.json",
        "data/manifest.json",
        "results/CHECKSUMS.txt",
    }
    missing = sorted(required - set(paths))
    failures = [f"missing required path: {path}" for path in missing]
    package_roots = sorted(path.parent.name for path in (root / "src").glob("*/__init__.py"))
    if package_roots != ["committor_emergence"]:
        failures.append(f"expected one package, found {package_roots}")
    for relative in paths:
        path = root / relative
        if not path.is_file() or path.is_symlink():
            failures.append(f"tracked path is not a regular file: {relative}")
            continue
        if path.stat().st_size == 0:
            failures.append(f"zero-byte tracked file: {relative}")
        if path.stat().st_size > 4 * 1024 * 1024:
            failures.append(f"tracked file exceeds 4 MiB: {relative}")
        parts = set(Path(relative).parts)
        if parts & FORBIDDEN_PATH_PARTS:
            failures.append(f"forbidden path component: {relative}")
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            failures.append(f"forbidden tracked suffix: {relative}")
        data = path.read_bytes()
        is_binary = b"\0" in data[:8192] or data.startswith(b"%PDF-")
        if is_binary and relative not in BINARY_ALLOWLIST:
            failures.append(f"undeclared binary file: {relative}")
        if relative.endswith(".pdf") and relative not in BINARY_ALLOWLIST:
            failures.append(f"undeclared PDF: {relative}")
    if failures:
        raise RepositoryCheckError("\n".join(failures))
    return {"tracked_files": len(paths), "binary_files": len(BINARY_ALLOWLIST)}


def check_portability(root: Path) -> dict[str, Any]:
    failures = []
    needles = ("PYTHON" + "PATH", "/opt/" + "homebrew", "sys.path." + "insert")
    for relative in _tracked(root):
        path = root / relative
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for needle in needles:
            if needle in text:
                failures.append(f"nonportable path injection or tool path in {relative}: {needle}")
    if failures:
        raise RepositoryCheckError("\n".join(failures))
    return {"forbidden_portability_hits": 0}


def check_environment(root: Path) -> dict[str, Any]:
    if sys.version_info[:2] != (3, 13):
        raise RepositoryCheckError(f"Python 3.13 is required, found {sys.version.split()[0]}")
    # Linux installs the CPU build of torch, whose version carries a "+cpu" local label
    observed = {name: importlib.metadata.version(name).split("+")[0] for name in EXPECTED_PACKAGES}
    if observed != EXPECTED_PACKAGES:
        raise RepositoryCheckError(f"package version drift: {observed}")
    return {"python": ".".join(map(str, sys.version_info[:3])), "packages": observed}


def check_data_licenses(root: Path) -> dict[str, Any]:
    committed = json.loads((root / "data" / "manifest.json").read_text())
    observed = build_manifest(root)
    if committed != observed:
        raise RepositoryCheckError("data manifest drift")
    required = {
        "id",
        "stable_identifier",
        "version",
        "url",
        "license",
        "license_basis",
        "access_terms",
        "redistribution",
    }
    for source in committed["sources"]:
        if set(source) != required or not all(
            source[field] not in (None, "") for field in required - {"url"}
        ):
            raise RepositoryCheckError(f"incomplete source license record: {source.get('id')}")
    return {
        "evidence_files": committed["entry_count"],
        "external_sources": sum(
            source["id"] != "project_generated" for source in committed["sources"]
        ),
    }


def check_checksums(root: Path) -> dict[str, Any]:
    checksum_path = root / "results" / "CHECKSUMS.txt"
    declared = {}
    for line in checksum_path.read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        declared[relative] = digest
    results = {
        path.relative_to(root).as_posix()
        for path in (root / "results").rglob("*")
        if path.is_file() and path != checksum_path
    }
    if set(declared) != results:
        raise RepositoryCheckError("result checksum path coverage drift")
    for relative, expected in declared.items():
        if _sha256(root / relative) != expected:
            raise RepositoryCheckError(f"result checksum drift: {relative}")
    return {"result_files": len(results)}


def run_all(root: Path | None = None) -> dict[str, Any]:
    """Run every repository check and return a summary."""
    repository = (root or repository_root()).resolve()
    stages = {
        "structure": check_structure(repository),
        "portability": check_portability(repository),
        "environment": check_environment(repository),
        "data_licenses": check_data_licenses(repository),
        "checksums": check_checksums(repository),
    }
    return {
        "schema": "committor-emergence-repository-checks/1",
        "all_pass": True,
        "required_stages": sorted(stages),
        "completed_stages": sorted(stages),
        "stages": stages,
    }
