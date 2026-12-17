"""Forecast scores on cohorts of new parents: unused seeds, dihedral composition and sparse parity."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .derive import auc, brier, load_rows, register

D30_STATISTICS = (
    "train_acc",
    "test_acc",
    "train_loss",
    "test_loss",
    "weight_norm",
    "test_acc_gain_500",
    "test_loss_slope_500",
    "train_loss_slope_500",
    "weight_norm_slope_500",
    "gen_gap",
)


def _forecast(rows: list[dict[str, str]], prefix: str) -> np.ndarray:
    return np.array([int(r[f"{prefix}_k"]) / int(r[f"{prefix}_b"]) for r in rows])


def _bin(forecast: np.ndarray, outcome: np.ndarray, mask: np.ndarray) -> list[int]:
    return [int(mask.sum()), int(outcome[mask].sum())]


def derive_cohort_forecast(root: Path, claim: dict) -> dict:
    """Reset (and carry) forecasts against each parent's own continuation."""
    rows = load_rows(root, claim["artifacts"][0].split(":")[-1])
    outcome = np.array([int(r["own_outcome"]) for r in rows])
    reset = _forecast(rows, "reset")
    result = {
        "n_parents": len(rows),
        "n_acquire": int(outcome.sum()),
        "auc": auc(reset.tolist(), outcome.tolist()),
        "brier": brier(reset.tolist(), outcome.tolist()),
        "base_rate_brier": brier([outcome.mean()] * len(rows), outcome.tolist()),
        "zero_forecast": _bin(reset, outcome, reset == 0),
        "forecast_one": _bin(reset, outcome, reset == 1),
    }
    if "cluster" in rows[0]:
        clusters = {r["cluster"] for r in rows}
        result["n_clusters"] = len(clusters)
        result["acquiring_clusters"] = len({r["cluster"] for r, y in zip(rows, outcome) if y})
    if "carry_k" in rows[0]:
        carry = _forecast(rows, "carry")
        result["carry_auc"] = auc(carry.tolist(), outcome.tolist())
        result["carry_brier"] = brier(carry.tolist(), outcome.tolist())
        result["carry_minus_reset_auc"] = result["carry_auc"] - result["auc"]
        result["carry_zero_forecast"] = _bin(carry, outcome, carry == 0)
        result["reset_minus_outcome"] = float((reset - outcome).mean())
        result["carry_minus_outcome"] = float((carry - outcome).mean())
        zero = reset == 0
        pulse = np.array([int(r["pulse_outcome"]) for r in rows])
        control = np.array([int(r["control_outcome"]) for r in rows])
        result["pulse_on_zero_forecast"] = [int(pulse[zero].sum()), int(zero.sum())]
        result["control_on_zero_forecast"] = [int(control[zero].sum()), int(zero.sum())]
    if "test_acc" in rows[0]:
        best = 0.0
        for name in D30_STATISTICS:
            value = auc([float(r[name]) for r in rows], outcome.tolist())
            best = max(best, value, 1 - value)
        result["best_free_statistic_auc"] = best
    return result


register("cohort_forecast", derive_cohort_forecast)
