"""Regenerate the derived tables and figures."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from .evidence.verify import verify_all
from .paths import repository_root
from .plotting.carry_reset import build as build_carry_reset
from .plotting.frontier import build as build_frontier

DERIVED_TABLES = ("claim_verification.json", "summary.json")
DERIVED_FIGURES = ("fig_carry_reset.pdf", "fig_frontier.pdf")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def generate(output_root: Path, root: Path | None = None) -> dict[str, Any]:
    """Generate all derived outputs into an empty or newly created directory."""
    repository = (root or repository_root()).resolve()
    output_root = Path(output_root)
    if output_root.exists() and any(output_root.iterdir()):
        raise ValueError(f"output directory must be empty: {output_root}")
    tables = output_root / "tables"
    figures = output_root / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    verification = verify_all(repository)
    _write_json(tables / "claim_verification.json", verification)
    summary = {
        "schema": "committor-emergence-summary/1",
        "n_claims": verification["n_claims"],
        "n_passing": verification["n_passing"],
        "breakdown": verification["breakdown"],
        "claim_ids": sorted(claim["id"] for claim in verification["claims"] if claim["checked"]),
    }
    _write_json(tables / "summary.json", summary)

    carry = build_carry_reset(out_dir=figures)
    frontier = build_frontier(out_dir=figures)
    generators = {
        "results/tables/claim_verification.json": "committor_emergence.regenerate.generate",
        "results/tables/summary.json": "committor_emergence.regenerate.generate",
        "results/figures/fig_carry_reset.pdf": "committor_emergence.plotting.carry_reset.build",
        "results/figures/fig_frontier.pdf": "committor_emergence.plotting.frontier.build",
    }
    rows = []
    for relative in (*DERIVED_TABLES, *DERIVED_FIGURES):
        kind = "tables" if relative in DERIVED_TABLES else "figures"
        path = output_root / kind / relative
        stored = f"results/{kind}/{relative}"
        rows.append(
            {
                "path": stored,
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
                "generator": generators[stored],
            }
        )
    return {
        "schema": "committor-emergence-output-manifest/1",
        "outputs": rows,
        "figure_inputs": {
            "fig_carry_reset.pdf": carry["input"],
            "fig_frontier.pdf": frontier["inputs"],
        },
        "all_stages_completed": True,
    }


def install_generated(generated_root: Path, root: Path | None = None) -> dict[str, Any]:
    """Copy the generated tables and figures into results/."""
    repository = (root or repository_root()).resolve()
    for name in DERIVED_TABLES:
        source = Path(generated_root) / "tables" / name
        target = repository / "results" / "tables" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    for name in DERIVED_FIGURES:
        source = Path(generated_root) / "figures" / name
        target = repository / "results" / "figures" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    return generate_manifest(repository)


def generate_manifest(root: Path | None = None) -> dict[str, Any]:
    """Output manifest of the committed tables and figures."""
    repository = (root or repository_root()).resolve()
    rows = []
    generators = {
        "results/tables/claim_verification.json": "committor_emergence.regenerate.generate",
        "results/tables/summary.json": "committor_emergence.regenerate.generate",
        "results/figures/fig_carry_reset.pdf": "committor_emergence.plotting.carry_reset.build",
        "results/figures/fig_frontier.pdf": "committor_emergence.plotting.frontier.build",
    }
    for relative, generator in sorted(generators.items()):
        path = repository / relative
        rows.append(
            {
                "path": relative,
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
                "generator": generator,
            }
        )
    data = json.loads((repository / "data" / "manifest.json").read_text())
    evidence = {entry["path"]: entry["sha256"] for entry in data["entries"]}
    carry_path = "results/tables/evidence/carry_reset/carry_reset_results.json"
    frontier_names = (
        "results/tables/evidence/frontier/released/polypythias_blimp_committor_data.csv",
        "results/tables/evidence/frontier/core/cohort_stats.json",
        "results/tables/evidence/frontier/core/x22_qt_trajectories.csv",
        "results/tables/evidence/frontier/core/modadd_field_cache.json",
    )
    return {
        "schema": "committor-emergence-output-manifest/1",
        "outputs": rows,
        "figure_inputs": {
            "fig_carry_reset.pdf": {"path": carry_path, "sha256": evidence[carry_path]},
            "fig_frontier.pdf": {name: evidence[name] for name in frontier_names},
        },
        "all_stages_completed": True,
    }


def check_generated(generated_root: Path, root: Path | None = None) -> None:
    """Check that regenerated outputs match the committed ones byte for byte."""
    repository = (root or repository_root()).resolve()
    for name in DERIVED_TABLES:
        if (Path(generated_root) / "tables" / name).read_bytes() != (
            repository / "results" / "tables" / name
        ).read_bytes():
            raise ValueError(f"generated table drift: {name}")
    for name in DERIVED_FIGURES:
        if (Path(generated_root) / "figures" / name).read_bytes() != (
            repository / "results" / "figures" / name
        ).read_bytes():
            raise ValueError(f"generated figure drift: {name}")
