"""Attention pulls, kinds of action and the freezing test on zero- and intermediate-forecast parents."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from .derive import load_rows, register

SEED = 20261108
DRAWS = 10_000
ACTIONS = ("pulse", "qk", "ov", "fam")
ARMS = ("ord", "supp1", "supp2", "rands2")


def _artifact(claim: dict, index: int) -> str:
    declared = claim["artifacts"][index]
    return declared.split(":", 1)[1] if ":" in declared else declared


def _boot_mean(rng: np.random.Generator, x) -> list[float]:
    x = np.asarray(x, float)
    means = x[rng.integers(0, len(x), (DRAWS, len(x)))].mean(1)
    return [float(x.mean()), *(float(v) for v in np.percentile(means, [2.5, 97.5]))]


def _signs(x) -> list[int]:
    x = np.asarray(x)
    return [int((x > 0).sum()), int((x < 0).sum()), int((x == 0).sum())]


def _action_rates(root: Path, name: str) -> dict[str, dict[str, list[int]]]:
    out: dict = defaultdict(lambda: defaultdict(dict))
    for r in load_rows(root, name):
        out[r["parent"]][r["action"]][int(r["branch"])] = int(r["outcome"])
    return {p: {a: [v[b] for b in sorted(v)] for a, v in arms.items()} for p, arms in out.items()}


def _gaps(root: Path, name: str) -> dict[str, dict[str, float]]:
    out: dict = defaultdict(dict)
    for r in load_rows(root, name):
        out[r["parent"]][r["action"]] = float(r["logit_gap"])
    return out


def derive_attention_freezing(root: Path, claim: dict) -> dict:
    """The pulse with query and key frozen, or as many value and output weights frozen."""
    outcomes = _action_rates(root, _artifact(claim, 0))
    gaps = _gaps(root, _artifact(claim, 1))
    parents = sorted(outcomes)
    rate = {
        a: np.array([np.mean(outcomes[p][a]) for p in parents]) for a in ("pulse", "pfq", "pfo")
    }
    rng = np.random.default_rng(SEED)
    result = {"n_parents": len(parents), "branches_per_arm": len(outcomes[parents[0]]["pulse"])}
    for arm in ("pulse", "pfq", "pfo"):
        result[f"rate_{arm}"] = float(rate[arm].mean())
        result[f"gap_{arm}"] = float(np.mean([gaps[p][arm] for p in parents]))
    for arm in ("pfq", "pfo"):
        difference = rate[arm] - rate["pulse"]
        result[f"{arm}_minus_pulse"] = _boot_mean(rng, difference)
        result[f"{arm}_minus_pulse_signs"] = _signs(difference)
        _boot_mean(rng, [gaps[p][arm] - gaps[p]["pulse"] for p in parents])  # keeps the draw order
    return result


def _suppression(rng: np.random.Generator, rows: list[dict[str, str]]) -> dict:
    q: dict = defaultdict(dict)
    gap: dict = defaultdict(dict)
    group = {}
    for r in rows:
        q[r["parent"]][r["arm"]] = int(r["reset_k"]) / int(r["reset_b"])
        gap[r["parent"]][r["arm"]] = float(r["logit_gap"])
        group[r["parent"]] = r["group"]
    result: dict = {"natural_gap_spread": float(np.std([g["ord"] for g in gap.values()]))}
    for label in ("S_intermediate", "S_one", "all"):
        ps = [p for p in q if label == "all" or group[p] == label]
        part: dict = {"n_parents": len(ps)}
        for arm in ARMS:
            part[f"mean_{arm}"] = float(np.mean([q[p][arm] for p in ps]))
        for a, b in (
            ("supp1", "ord"),
            ("supp2", "ord"),
            ("rands2", "ord"),
            ("supp2", "rands2"),
            ("supp1", "rands2"),
        ):
            difference = [q[p][a] - q[p][b] for p in ps]
            part[f"{a}_minus_{b}"] = _boot_mean(rng, difference)
            part[f"{a}_minus_{b}_signs"] = _signs(difference)
        for arm in ("supp1", "supp2", "rands2"):
            part[f"gap_shift_{arm}"] = float(np.mean([gap[p][arm] - gap[p]["ord"] for p in ps]))
        result[label] = part
    return result


def derive_attention_suppression(root: Path, claim: dict) -> dict:
    """Pushing query attention off the matching example at two strengths and a random change."""
    result = _suppression(np.random.default_rng(SEED), load_rows(root, _artifact(claim, 0)))
    flat = {"natural_gap_spread": result["natural_gap_spread"]}
    for label, part in result.items():
        if isinstance(part, dict):
            flat.update({f"{label}/{key}": value for key, value in part.items()})
    return flat


def derive_action_kinds(root: Path, claim: dict) -> dict:
    """Held-out acquisition by kind of action, and per-run choice against fixed actions."""
    outcomes = _action_rates(root, _artifact(claim, 0))
    parents = sorted(outcomes)
    rng = np.random.default_rng(SEED)
    _suppression(rng, load_rows(root, _artifact(claim, 1)))  # draws precede these in the analysis
    scoring = {p: {a: np.mean(outcomes[p][a][:8]) for a in ACTIONS} for p in parents}
    held_out = {p: {a: np.mean(outcomes[p][a][8:]) for a in ACTIONS} for p in parents}
    pooled = {a: np.mean([scoring[p][a] for p in parents]) for a in ACTIONS}
    fixed = max(ACTIONS, key=lambda a: pooled[a])
    chosen = []
    for p in parents:
        top = max(scoring[p].values())
        best = [a for a in ACTIONS if scoring[p][a] == top]
        chosen.append(float(np.mean([held_out[p][a] for a in best])))
    chosen = np.array(chosen)
    fixed_rate = np.array([held_out[p][fixed] for p in parents])
    pulse_rate = np.array([held_out[p]["pulse"] for p in parents])
    result = {"n_parents": len(parents), "fixed_action": fixed}
    for a in ACTIONS:
        result[f"held_out_{a}"] = float(np.mean([held_out[p][a] for p in parents]))
    result["per_run_rate"] = float(chosen.mean())
    result["per_run_minus_fixed"] = _boot_mean(rng, chosen - fixed_rate)
    result["per_run_minus_fixed_signs"] = _signs(chosen - fixed_rate)
    result["per_run_minus_pulse"] = _boot_mean(np.random.default_rng(SEED), chosen - pulse_rate)
    result["per_run_minus_pulse_signs"] = _signs(chosen - pulse_rate)
    return result


def derive_attention_strength(root: Path, claim: dict) -> dict:
    """Committor after 50 updates of a pull on query and key, or other edits, by forecast stratum."""
    rows = load_rows(root, _artifact(claim, 0))
    q: dict = defaultdict(lambda: defaultdict(dict))
    accuracy: dict = defaultdict(list)
    for r in rows:
        q[r["stratum"]][r["arm"]][r["parent"]] = int(r["reset_k"]) / int(r["reset_b"])
        accuracy[(r["stratum"], r["arm"])].append(float(r["post_edit_accuracy"]))
    result = {f"n_{s}": len(q[s]["ord"]) for s in ("zero", "intermediate")}
    for s, arms in (
        ("zero", ("ord", "qk1", "qk2", "qk3", "ov", "rand")),
        ("intermediate", ("ord", "wrong", "ov", "rand")),
    ):
        for arm in arms:
            result[f"{s}_{arm}"] = float(np.mean(list(q[s][arm].values())))
    difference = [
        q["intermediate"]["wrong"][p] - q["intermediate"]["ord"][p]
        for p in q["intermediate"]["ord"]
    ]
    result["intermediate_wrong_minus_ord_signs"] = _signs(difference)
    result["zero_qk3_accuracy_range"] = [
        min(accuracy[("zero", "qk3")]),
        max(accuracy[("zero", "qk3")]),
    ]
    return result


register("attention_strength", derive_attention_strength)
register("attention_freezing", derive_attention_freezing)
register("attention_suppression", derive_attention_suppression)
register("action_kinds", derive_action_kinds)
