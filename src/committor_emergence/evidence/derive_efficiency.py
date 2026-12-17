"""Estimator-cost frontier."""

from __future__ import annotations

from pathlib import Path

from .derive import load_json, register


def derive_estimator_cost(root: Path, claim: dict) -> dict:
    """Child count can fall to two at full horizon; the horizon itself cannot."""
    payload = load_json(root, "estimator/reduced_committor_results.json")
    frontier = {(record["k"], record["hfrac"]): record for record in payload["frontier"]}
    horizon_fractions = (0.25, 0.5, 0.75, 1.0)
    horizon_auc = [frontier[(2, fraction)]["transfer_auc"] for fraction in horizon_fractions]
    best = payload["best_config"]
    full = payload["full_committor"]
    return {
        "n_runs": payload["n_runs_total"],
        "n_clusters": payload["n_clusters"],
        "n_dropped": payload["n_dropped"],
        "systems": sorted(payload["systems"]),
        "k2_cost_fraction": best["cost_fraction"],
        "k2_r2": frontier[(2, 1.0)]["r2_qfull"],
        "k2_spearman": best["spearman_qfull"],
        "k2_transfer_auc": best["transfer_auc"],
        "full_transfer_auc": full["transfer_auc"],
        "full_cost_fraction": full["cost_fraction"],
        "horizon_fractions": list(horizon_fractions),
        "horizon_auc": horizon_auc,
        "horizon_truncation_degrades": horizon_auc == sorted(horizon_auc),
        "shortened_horizon_fails": horizon_auc[0] < 0.6,
        # Full-horizon transfer AUC of 1.0 is direct measurement monotonicity,
        # not evidence that a learned predictor generalizes.
        "full_horizon_auc_is_direct_measurement": horizon_auc[-1] == 1.0,
        "history_transfer_baseline": payload["history_transfer_baseline"],
    }


register("estimator_cost", derive_estimator_cost)
