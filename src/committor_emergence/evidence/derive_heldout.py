"""Held-out wider model and 40-key task: forecast scores and the pulse on zero-forecast parents."""

from __future__ import annotations

from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np

from .derive import auc, brier, load_rows, register

BOOTSTRAP_SEED = 20261108
BOOTSTRAP_DRAWS = 10_000


def _artifact(claim: dict, index: int) -> str:
    declared = claim["artifacts"][index]
    return declared.split(":", 1)[1] if ":" in declared else declared


def _bootstrap_auc(forecast: np.ndarray, outcome: np.ndarray) -> list[float]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(forecast)
    values = []
    for _ in range(BOOTSTRAP_DRAWS):
        index = rng.integers(0, n, n)
        if outcome[index].min() == outcome[index].max():
            continue
        values.append(auc(forecast[index].tolist(), outcome[index].tolist()))
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def _sign_p(up: int, down: int) -> float:
    n = up + down
    tail = sum(comb(n, k) for k in range(max(up, down), n + 1)) / 2**n
    return min(1.0, 2 * tail)


def derive_heldout_pulse(root: Path, claim: dict) -> dict:
    """Forecast against each parent's own continuation, then pulse against control."""
    parents = load_rows(root, _artifact(claim, 0))
    forecast = np.array([int(r["reset_k"]) / int(r["reset_b"]) for r in parents])
    outcome = np.array([int(r["own_outcome"]) for r in parents])
    zero = forecast == 0
    arms = defaultdict(dict)
    for r in load_rows(root, _artifact(claim, 1)):
        arms[(r["parent"], r["arm"])][int(r["deployment"])] = int(r["outcome"])
    zero_parents = [r["parent"] for r, z in zip(parents, zero, strict=True) if z]
    if len({p for p, _ in arms}) != len(zero_parents):
        raise ValueError("pulse records must cover exactly the zero-forecast parents")
    pulse = [arms[(p, "pulse")][0] for p in zero_parents]
    control = [arms[(p, "control")][0] for p in zero_parents]
    up = sum(a > b for a, b in zip(pulse, control, strict=True))
    down = sum(a < b for a, b in zip(pulse, control, strict=True))
    acquirers = forecast[outcome == 1]
    return {
        "n_parents": len(parents),
        "n_acquire": int(outcome.sum()),
        "auc": auc(forecast.tolist(), outcome.tolist()),
        "auc_ci95": _bootstrap_auc(forecast, outcome),
        "brier": brier(forecast.tolist(), outcome.tolist()),
        "base_rate_brier": brier([outcome.mean()] * len(outcome), outcome.tolist()),
        "acquirers_at_most_3_16": int((acquirers <= 3 / 16).sum()),
        "n_zero_forecast": int(zero.sum()),
        "zero_forecast_acquiring": int(outcome[zero].sum()),
        "pulse_converted": [sum(pulse), len(pulse)],
        "control_converted": [sum(control), len(control)],
        "pulse_sign_p": _sign_p(up, down),
        "pulse_branches": [
            sum(v for p in zero_parents for v in arms[(p, "pulse")].values()),
            sum(len(arms[(p, "pulse")]) for p in zero_parents),
        ],
        "control_branches": [
            sum(v for p in zero_parents for v in arms[(p, "control")].values()),
            sum(len(arms[(p, "control")]) for p in zero_parents),
        ],
    }


register("heldout_pulse", derive_heldout_pulse)
