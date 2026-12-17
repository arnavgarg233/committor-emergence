"""Four-panel summary figure."""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ..evidence import derive_frontier as D  # noqa: E402
from ..paths import repository_root  # noqa: E402
from .style import OKABE_ITO, PDF_METADATA, SEMANTIC  # noqa: E402

REPOSITORY = repository_root()
EVIDENCE_SOURCE = REPOSITORY / "results" / "tables" / "evidence" / "frontier"
FRONTIER_SOURCE = EVIDENCE_SOURCE
DEFAULT_OUT = REPOSITORY / "results" / "figures"
NAME = "fig_frontier"

RC_PARAMS = {
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "font.family": "DejaVu Sans",
    "font.size": 7.5,
    "axes.titlesize": 8,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.1,
    "lines.markersize": 3.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.hashsalt": "committor-iclr2027-frontier",
}
SIZE_COLOUR = {
    "31m": OKABE_ITO["green"],
    "70m": OKABE_ITO["vermillion"],
    "160m": OKABE_ITO["blue"],
    "410m": OKABE_ITO["purple"],
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _panel_label(axis, letter: str) -> None:
    axis.text(
        -0.17,
        1.07,
        letter,
        transform=axis.transAxes,
        fontsize=9,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


# panel a: released-family sustained-crossing split


def _polypythias_trajectories(root: Path) -> dict:
    trajectories: dict[tuple[str, str], list[tuple[int, float]]] = collections.defaultdict(list)
    path = root / "released/polypythias_blimp_committor_data.csv"
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            trajectories[(row["size"], row["seed"])].append(
                (int(float(row["step"])), float(row["blimp_acc"]))
            )
    for key in trajectories:
        trajectories[key].sort()
    return trajectories


def panel_split(axis, split: dict) -> None:
    trajectories = _polypythias_trajectories(EVIDENCE_SOURCE)
    seeds_by_size: dict[str, list[str]] = collections.defaultdict(list)
    for size, seed in trajectories:
        seeds_by_size[size].append(seed)

    for size, theta, count, total in zip(
        split["split_sizes"],
        split["thresholds"],
        split["acquire_counts"],
        split["seed_counts"],
        strict=True,
    ):
        seeds = sorted(seeds_by_size[size], key=int)
        crossings = [D.sustained_crossing(trajectories[(size, seed)], theta) for seed in seeds]
        grid = sorted(
            {step for seed in seeds for step, _ in trajectories[(size, seed)] if step > 0}
        )
        xs, ys = [], []
        for step in grid:
            acquired = sum(1 for value in crossings if value is not None and value <= step)
            xs.append(step)
            ys.append(acquired / len(seeds))
        axis.plot(
            xs,
            ys,
            marker="o",
            markersize=2.0,
            color=SIZE_COLOUR[size],
            label=rf"{size.upper()} $\theta$={theta:.2f}: {count}/{total}",
        )
    axis.axhline(0.5, color=SEMANTIC["grid"], linewidth=0.7, linestyle=(0, (4, 3)))
    axis.set_xscale("log")
    axis.set_xlim(right=2.6e5)
    axis.set_ylim(-0.05, 1.42)
    axis.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    axis.set_xlabel("released training step")
    axis.set_ylabel("fraction of seeds acquired")
    axis.set_title("PolyPythias acquisition by seed", pad=4)
    axis.legend(loc="upper left", ncols=2, handlelength=1.1, columnspacing=0.7)


# panel b: committor against the recorded observables


def panel_field(axis, field_gap: dict) -> None:
    cache = json.loads((FRONTIER_SOURCE / "core/modadd_field_cache.json").read_text())
    states = cache["states"]
    seeds = list(range(400, 416))
    pooled = [states[f"seed_{seed}"] for seed in seeds] + [
        states[f"seed_{seed}_sib9000"] for seed in seeds
    ]
    labels = [row["outcome"] for row in pooled]
    scores = [
        (name, D.free_auc([row["metrics"][name] for row in pooled], labels))
        for name in field_gap["field_metrics"]
    ]
    scores.sort(key=lambda item: item[1])
    positions = list(range(len(scores)))
    axis.barh(
        positions,
        [value for _, value in scores],
        height=0.68,
        color=SEMANTIC["null"],
        edgecolor="none",
    )
    axis.barh(
        [len(scores) + 0.6],
        [field_gap["pooled_q_auc"]],
        height=0.68,
        color=SEMANTIC["committor"],
        edgecolor="none",
    )
    axis.set_yticks(positions + [len(scores) + 0.6])
    axis.set_yticklabels(
        [name.replace("_", " ") for name, _ in scores] + ["committor"], fontsize=5.6
    )
    axis.set_xlim(0.4, 1.02)
    axis.set_xlabel("pooled discrimination of fate (AUC)")
    axis.set_title("Comparator AUC", pad=4)
    low, high = field_gap["gap_ci95"]
    axis.text(
        0.98,
        0.06,
        f"gap {field_gap['pooled_gap']:.3f}, 95% CI [{low:.3f}, {high:.3f}]",
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.2,
    )


# panel c: strict matched-pair diversity control


def panel_control(axis, control: dict) -> None:
    payload = json.loads((EVIDENCE_SOURCE / "core/cohort_stats.json").read_text())
    recipients = payload["patches"]["p8"]["recipients"]
    positions = list(range(len(recipients)))
    for index, record in enumerate(recipients):
        base = float(record["baseline_q"])
        treat = float(record["diversity_q"])
        colour = SEMANTIC["steered"] if treat > base else SEMANTIC["null"]
        axis.plot([index, index], [base, treat], color=colour, linewidth=1.4, zorder=1)
    axis.scatter(
        positions,
        [float(record["diversity_q"]) for record in recipients],
        marker="s",
        s=24,
        color=SEMANTIC["steered"],
        zorder=3,
        label="diversity arm",
    )
    axis.scatter(
        positions,
        [float(record["baseline_q"]) for record in recipients],
        marker="o",
        s=26,
        facecolor="white",
        edgecolor=SEMANTIC["control"],
        linewidth=1.1,
        zorder=4,
        label="matched baseline arm",
    )
    axis.set_xticks(positions)
    axis.set_xticklabels([str(record["seed"]) for record in recipients], rotation=45, fontsize=6.2)
    axis.set_ylim(-0.06, 1.32)
    axis.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    axis.set_xlabel("recipient parent")
    axis.set_ylabel(r"committor $\hat{q}_H$")
    axis.set_title("Diversity pulse against matched baseline", pad=4)
    axis.legend(loc="upper left", ncols=2, handlelength=1.1, columnspacing=0.7)
    axis.text(
        0.98,
        0.06,
        f"{control['wins']} wins, {control['ties']} tie, {control['losses']} losses; "
        f"sign $p$ = {control['sign_p_drop_ties']:.4f}",
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.2,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0},
    )


# panel d: how early the fate is decided


def panel_timing(axis, timing: dict) -> None:
    path = EVIDENCE_SOURCE / "core/x22_qt_trajectories.csv"
    with path.open(newline="") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row["system"] == "modadd" and row["cohort"] == "prior_cohort"
        ]
    parents: dict[str, list[dict]] = collections.defaultdict(list)
    for row in rows:
        parents[row["seed"]].append(row)
    for seed in parents:
        parents[seed].sort(key=lambda row: int(row["t"]))

    seen: set[str] = set()
    for seed in sorted(parents, key=int):
        trajectory = parents[seed]
        steps = [int(row["t"]) for row in trajectory]
        values = [float(row["q"]) for row in trajectory]
        acquirer = trajectory[0]["outcome"] == "grok"
        reversal = int(seed) in timing["reversal_seeds"]
        if acquirer:
            kind, colour, style, alpha, width = "acquirer", SEMANTIC["acquirer"], "-", 1.0, 1.3
        elif reversal:
            kind, colour, style, alpha, width = (
                "late reversal",
                SEMANTIC["non_acquirer"],
                (0, (3, 2)),
                1.0,
                1.1,
            )
        else:
            kind, colour, style, alpha, width = (
                "flat non-acquirer",
                SEMANTIC["non_acquirer"],
                "-",
                0.45,
                1.0,
            )
        counts = {"acquirer": timing["n_acquirers"], "late reversal": timing["n_reversals"]}
        label = None
        if kind not in seen:
            seen.add(kind)
            total = counts.get(
                kind, timing["n_parents"] - timing["n_acquirers"] - timing["n_reversals"]
            )
            label = f"{kind} ({total})"
        axis.plot(
            steps,
            values,
            marker="o",
            markersize=2.6,
            color=colour,
            linestyle=style,
            alpha=alpha,
            linewidth=width,
            label=label,
        )
    axis.axhline(0.5, color=SEMANTIC["grid"], linewidth=0.7, linestyle=(0, (4, 3)))
    axis.axvline(
        timing["headline_step"], color=SEMANTIC["prediction"], linewidth=0.9, linestyle=(0, (2, 2))
    )
    axis.set_xscale("log")
    axis.set_ylim(-0.06, 1.62)
    axis.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    axis.set_xlabel("parent step")
    axis.set_ylabel(r"committor $\hat{q}_H$")
    axis.set_title("Restart estimate over training", pad=4)
    axis.legend(loc="upper left", ncols=2, handlelength=1.1, columnspacing=0.7)
    low, high = timing["pct_range"]
    axis.text(
        0.03,
        0.10,
        f"both acquirers above 0.5 from step {timing['headline_step']}\n"
        f"= {low:.2f}% and {high:.2f}% of time to event",
        transform=axis.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.2,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0},
    )


# build


def build(out_dir: Path = DEFAULT_OUT) -> dict:
    out_dir = Path(out_dir)
    split = D.derive_polypythias_split(EVIDENCE_SOURCE, {})
    field_gap = D.derive_modadd_field_gap(FRONTIER_SOURCE, {}, source_root=EVIDENCE_SOURCE)
    control = D.derive_icl_diversity_control(EVIDENCE_SOURCE, {})
    timing = D.derive_commitment_time(EVIDENCE_SOURCE, {})

    plt.rcdefaults()
    plt.rcParams.update(RC_PARAMS)
    figure, axes = plt.subplots(2, 2, figsize=(6.75, 5.0))
    panel_split(axes[0][0], split)
    panel_field(axes[0][1], field_gap)
    panel_control(axes[1][0], control)
    panel_timing(axes[1][1], timing)
    for axis, letter in zip(axes.ravel(), "abcd", strict=True):
        _panel_label(axis, letter)
    figure.tight_layout(pad=0.5, w_pad=1.6, h_pad=1.4)

    out_dir.mkdir(parents=True, exist_ok=True)
    pdf = out_dir / f"{NAME}.pdf"
    figure.savefig(pdf, metadata=PDF_METADATA, bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)

    inputs = {
        "foundational:released/polypythias_blimp_committor_data.csv": _sha256(
            EVIDENCE_SOURCE / "released/polypythias_blimp_committor_data.csv"
        ),
        "foundational:core/cohort_stats.json": _sha256(EVIDENCE_SOURCE / "core/cohort_stats.json"),
        "foundational:core/x22_qt_trajectories.csv": _sha256(
            EVIDENCE_SOURCE / "core/x22_qt_trajectories.csv"
        ),
        "frontier:core/modadd_field_cache.json": _sha256(
            FRONTIER_SOURCE / "core/modadd_field_cache.json"
        ),
    }
    return {
        "schema": "committor-emergence-frontier-figure/1",
        "name": NAME,
        "panels": {
            "a": {"claim": "C-FRONTIER-POP-SPLIT", "renderer": "panel_split"},
            "b": {"claim": "C-FRONTIER-FIELD-GAP", "renderer": "panel_field"},
            "c": {"claim": "C-FRONTIER-ICL-CONTROL", "renderer": "panel_control"},
            "d": {"claim": "C-FRONTIER-COMMIT-TIME", "renderer": "panel_timing"},
        },
        "inputs": inputs,
        "outputs": {
            f"{NAME}.pdf": {"bytes": pdf.stat().st_size, "sha256": _sha256(pdf)},
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--manifest", type=Path, default=None)
    args = parser.parse_args(argv)
    manifest = build(args.out)
    if args.manifest is not None:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
