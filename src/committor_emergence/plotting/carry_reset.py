"""Carry versus reset figure."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..paths import repository_root

REPOSITORY = repository_root()
DEFAULT_RESULTS = (
    REPOSITORY / "results" / "tables" / "evidence" / "carry_reset" / "carry_reset_results.json"
)
DEFAULT_OUT = REPOSITORY / "results" / "figures"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(results_path: Path = DEFAULT_RESULTS, out_dir: Path = DEFAULT_OUT) -> dict:
    results_path = Path(results_path)
    out_dir = Path(out_dir)
    results = json.loads(results_path.read_text())
    if results["sign_test"]["passes"] is not True:
        raise ValueError("the carry-reset sign test did not pass")

    parents = results["parents"]
    labels = [row["parent_id"].removeprefix("seed_") for row in parents]
    reset = [row["reset_full"]["q_hat"] for row in parents]
    carry = [row["carry_full"]["q_hat"] for row in parents]
    x = list(range(len(parents)))

    plt.rcdefaults()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, ax = plt.subplots(figsize=(6.7, 3.25), constrained_layout=True)
    for index, row in enumerate(parents):
        color = "#2C7FB8" if row["effect"] > 0 else "#777777"
        ax.plot([index, index], [reset[index], carry[index]], color=color, linewidth=1.5, zorder=1)
    ax.scatter(
        x,
        reset,
        marker="o",
        s=42,
        facecolor="white",
        edgecolor="#D95F02",
        linewidth=1.4,
        label="Reset full",
        zorder=3,
    )
    ax.scatter(
        x,
        carry,
        marker="s",
        s=38,
        facecolor="#2C7FB8",
        edgecolor="#2C7FB8",
        linewidth=1.0,
        label="Carry full",
        zorder=4,
    )
    ax.set_xticks(x, labels)
    ax.set_xlabel("Independently trained transition parent")
    ax.set_ylabel(r"Estimated acquisition probability $\hat{q}_H$")
    ax.set_ylim(-0.055, 1.055)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    sign_test = results["sign_test"]
    ax.text(
        0.99,
        0.04,
        f"{sign_test['n_positive']}/{sign_test['n_parents']} positive, {sign_test['n_tied']} tie; exact one-sided p = {sign_test['one_sided_sign_p']:.8f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    pdf = out_dir / "fig_carry_reset.pdf"
    metadata = {
        "Title": "Carry-full versus reset-full acquisition by parent",
        "Author": "Anonymous",
        "CreationDate": None,
        "ModDate": None,
    }
    fig.savefig(pdf, metadata=metadata)
    plt.close(fig)

    manifest = {
        "schema": "committor-emergence-carry_reset-figure/1",
        "input": {
            "path": "results/tables/evidence/carry_reset/carry_reset_results.json",
            "sha256": _sha256(results_path),
        },
        "outputs": {
            "fig_carry_reset.pdf": {"bytes": pdf.stat().st_size, "sha256": _sha256(pdf)},
        },
        "sign_test": sign_test,
    }
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    manifest = build(args.results, args.out)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
