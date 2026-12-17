"""Repository checks, environment and data sources."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from committor_emergence.paths import contained_path
from committor_emergence.repository_checks import (
    check_checksums,
    check_data_licenses,
    check_environment,
    check_portability,
    check_structure,
)

ROOT = Path(__file__).resolve().parents[1]


def test_structure_and_portability_checks_pass() -> None:
    structure = check_structure(ROOT)
    portability = check_portability(ROOT)
    assert structure["tracked_files"] > 0
    assert structure["binary_files"] == 3
    assert portability["forbidden_portability_hits"] == 0


def test_environment_lock_and_runtime_are_exact() -> None:
    report = check_environment(ROOT)
    assert report["python"].startswith("3.13.")
    assert report["packages"] == {
        "matplotlib": "3.11.0",
        "numpy": "2.5.1",
        "scipy": "1.18.0",
        "torch": "2.13.0",
    }


def test_external_source_versions_hashes_and_licenses_are_complete() -> None:
    report = check_data_licenses(ROOT)
    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    assert report["evidence_files"] == manifest["entry_count"]
    assert report["external_sources"] == 6
    assert all(entry["bytes"] > 0 and len(entry["sha256"]) == 64 for entry in manifest["entries"])
    assert all(entry["license"] and entry["version"] for entry in manifest["entries"])
    external = [s for s in manifest["sources"] if s["id"] != "project_generated"]
    assert all(source["version"] != "unknown" for source in external)
    assert all(
        source["redistribution"].startswith("derived summary statistics only")
        for source in external
    )
    no_license = {s["id"] for s in external if s["redistribution"].endswith("states no license")}
    assert no_license == {"polypythias_evals", "k2_public_logs"}


def test_result_checksums_are_exact() -> None:
    report = check_checksums(ROOT)
    assert report["result_files"] > 0


def test_scripts_are_thin_and_do_not_inject_import_paths() -> None:
    scripts = sorted((ROOT / "scripts").glob("*.py"))
    assert {path.name for path in scripts} == {
        "regenerate_results.py",
        "verify_claims.py",
        "verify_repository.py",
    }
    forbidden = "PYTHON" + "PATH"
    for path in scripts:
        text = path.read_text()
        assert len(text.splitlines()) <= 12
        assert "sys.path" not in text
        assert forbidden not in text


def test_safe_path_resolver_rejects_escape_and_symlink(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    (root / "safe.json").write_text("{}\n")
    assert contained_path(root, "safe.json") == (root / "safe.json").resolve()
    with pytest.raises(ValueError, match="unsafe"):
        contained_path(root, "../escape.json")
    outside = tmp_path / "outside.json"
    outside.write_text("{}\n")
    link = root / "link.json"
    try:
        os.symlink(outside, link)
    except OSError as error:
        pytest.fail(f"symlink test setup failed instead of being skipped: {error}")
    with pytest.raises(ValueError, match="symlink"):
        contained_path(root, "link.json")
