"""Intervention blocks, the 100,000-update extension and modular addition, per parent."""

from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

from .derive import load_json, load_rows, register
from .derive_rerun import exact_percentile_bootstrap


def _artifact(claim: dict, index: int = 0) -> str:
    declared = claim["artifacts"][index]
    return declared.split(":", 1)[1] if ":" in declared else declared


def _contrast(values: list[Fraction]) -> dict:
    positive = sum(v > 0 for v in values)
    negative = sum(v < 0 for v in values)
    untied = positive + negative
    sign = sum(math.comb(untied, k) for k in range(positive, untied + 1)) / 2**untied
    return {
        "point": float(sum(values) / len(values)),
        "interval": exact_percentile_bootstrap(values),
        "signs": [positive, negative, len(values) - untied],
        "sign_p": sign,
    }


def derive_intervention_blocks(root: Path, claim: dict) -> dict:
    """Treatment, control and random change over the four parent-disjoint ICL blocks."""
    rows = [
        {
            "block": r["block"],
            "treatment": int(r["aligned_pulse"]),
            "control": int(r["ordinary_training"]),
            "random_change": int(r["random_change"]),
        }
        for r in load_rows(root, _artifact(claim, 0))
    ]
    fresh = load_json(root, _artifact(claim, 1))["parent_rows"]
    rows += [
        {
            "block": "1300s",
            "treatment": int(r["outcomes"]["diversity_k10_w50"]),
            "control": int(r["outcomes"]["baseline_w50"]),
            "random_change": int(r["outcomes"]["sham_normdir_w50"]),
        }
        for r in fresh
    ]
    blocks = list(dict.fromkeys(r["block"] for r in rows))
    per_block = []
    for block in blocks:
        part = [r for r in rows if r["block"] == block]
        effect = _contrast([Fraction(r["treatment"] - r["control"]) for r in part])
        per_block.append(
            [
                len(part),
                sum(r["treatment"] for r in part),
                sum(r["control"] for r in part),
                effect["point"],
                *effect["interval"],
            ]
        )
    control = _contrast([Fraction(r["treatment"] - r["control"]) for r in rows])
    random_change = _contrast([Fraction(r["treatment"] - r["random_change"]) for r in rows])
    return {
        "blocks": blocks,
        "block_parents_treatment_control_rd_ci95": per_block,
        "n_parents": len(rows),
        "treatment_acquisitions": sum(r["treatment"] for r in rows),
        "control_acquisitions": sum(r["control"] for r in rows),
        "random_change_acquisitions": sum(r["random_change"] for r in rows),
        "treatment_minus_control": control["point"],
        "treatment_minus_control_ci95": control["interval"],
        "treatment_minus_control_signs": control["signs"],
        "treatment_minus_control_sign_p": control["sign_p"],
        "treatment_minus_random_change": random_change["point"],
        "treatment_minus_random_change_ci95": random_change["interval"],
        "treatment_minus_random_change_signs": random_change["signs"],
        "treatment_minus_random_change_sign_p": random_change["sign_p"],
    }


def derive_factorial_controls(root: Path, claim: dict) -> dict:
    """The 42 factorial parents against ordinary training and the random change."""
    rows = load_rows(root, _artifact(claim, 0))
    factorial = {r["parent"]: r for r in load_rows(root, _artifact(claim, 1))}
    matches = len(rows) == len(factorial) and all(
        factorial[r["parent"]]["novel_coherent"] == r["aligned_pulse"]
        and factorial[r["parent"]]["familiar_coherent"] == r["familiar_replay"]
        and factorial[r["parent"]]["novel_deranged_r0"] == r["novel_shuffle"]
        for r in rows
    )
    shuffle = _contrast(
        [Fraction(int(r["novel_shuffle"]) - int(r["ordinary_training"])) for r in rows]
    )
    aligned = _contrast([Fraction(int(r["aligned_pulse"]) - int(r["novel_shuffle"])) for r in rows])
    return {
        "n_parents": len(rows),
        "ordinary_training": sum(int(r["ordinary_training"]) for r in rows),
        "random_change": sum(int(r["random_change"]) for r in rows),
        "novel_shuffle": sum(int(r["novel_shuffle"]) for r in rows),
        "shuffle_minus_ordinary": shuffle["point"],
        "shuffle_minus_ordinary_ci95": shuffle["interval"],
        "aligned_minus_shuffle": aligned["point"],
        "aligned_minus_shuffle_ci95": aligned["interval"],
        "aligned_minus_shuffle_signs": aligned["signs"],
        "matches_factorial_records": matches,
    }


def derive_horizon_extension(root: Path, claim: dict) -> dict:
    """The 16-parent replication continued from 10,000 to 100,000 updates."""
    rows = load_rows(root, _artifact(claim, 0))
    replication = {r["parent"]: r for r in load_rows(root, _artifact(claim, 1))}
    at_10k = [Fraction(int(r["treatment_10000"]) - int(r["control_10000"])) for r in rows]
    at_100k = [Fraction(int(r["treatment_100000"]) - int(r["control_100000"])) for r in rows]
    change = _contrast([b - a for a, b in zip(at_10k, at_100k, strict=True)])
    late = _contrast(at_100k)
    n = len(rows)
    treated_10k = sum(int(r["treatment_10000"]) for r in rows)
    control_10k = sum(int(r["control_10000"]) for r in rows)
    rd_10k = Fraction(treated_10k - control_10k, n)
    return {
        "n_parents": n,
        "treatment_acquisitions": [treated_10k, sum(int(r["treatment_100000"]) for r in rows)],
        "control_acquisitions": [control_10k, sum(int(r["control_100000"]) for r in rows)],
        "risk_difference_10000": float(rd_10k),
        "risk_difference_100000": late["point"],
        "risk_difference_100000_ci95": late["interval"],
        "change": change["point"],
        "change_ci95": change["interval"],
        # acquisition is absorbing, so later outcomes can only add acquisitions in either arm
        "attainable_change": [
            float(Fraction(treated_10k - n, n) - rd_10k),
            float(Fraction(n - control_10k, n) - rd_10k),
        ],
        "matches_replication_records": len(rows) == len(replication)
        and all(
            replication[r["parent"]]["treatment_outcome"] == r["treatment_10000"]
            and replication[r["parent"]]["control_outcome"] == r["control_10000"]
            for r in rows
        ),
    }


def derive_modadd_intervention(root: Path, claim: dict) -> dict:
    """Modular addition: eight parents, outcomes at a fixed number of updates after the pulse."""
    rows = load_rows(root, _artifact(claim))
    arms = ("treatment_event", "control_event", "random_change_event")

    def outcomes(horizon: int) -> list[list[int]]:
        return [[int(r[arm] != "" and int(r[arm]) <= horizon) for arm in arms] for r in rows]

    scored = outcomes(int(claim["horizon"]))
    control = _contrast([Fraction(t - c) for t, c, _ in scored])
    random_change = _contrast([Fraction(t - s) for t, _, s in scored])
    return {
        "n_parents": len(rows),
        "acquisitions": [sum(o[i] for o in scored) for i in range(3)],
        "acquisitions_at_50000": [sum(o[i] for o in outcomes(50_000)) for i in range(3)],
        "acquisitions_at_90000": [sum(o[i] for o in outcomes(90_000)) for i in range(3)],
        "treatment_minus_control": control["point"],
        "treatment_minus_control_ci95": control["interval"],
        "treatment_minus_control_signs": control["signs"],
        "treatment_minus_control_sign_p": control["sign_p"],
        "treatment_minus_random_change": random_change["point"],
        "treatment_minus_random_change_ci95": random_change["interval"],
        "treatment_minus_random_change_signs": random_change["signs"],
        "treatment_minus_random_change_sign_p": random_change["sign_p"],
    }


register("intervention_blocks", derive_intervention_blocks)
register("factorial_controls", derive_factorial_controls)
register("horizon_extension", derive_horizon_extension)
register("modadd_intervention", derive_modadd_intervention)


def derive_dose_strata(root: Path, claim: dict) -> dict:
    """Treatment minus control by dose within the starting-forecast strata (Table 7)."""
    rows = load_json(root, _artifact(claim))["parent_rows"]
    out: dict = {"doses": [10, 25, 50, 75]}
    for stratum in ("q=0", "0<q<0.5"):
        part = [r for r in rows if r["q_stratum"] == stratum]
        out[f"parents_{stratum}"] = len(part)
        out[f"treatment_minus_control_{stratum}"] = [
            float(
                sum(
                    Fraction(
                        int(r["treatment_outcomes"][str(d)]) - int(r["control_outcomes"][str(d)])
                    )
                    for r in part
                )
                / len(part)
            )
            for d in out["doses"]
        ]
    return out


register("dose_strata", derive_dose_strata)


def derive_reversed_target(root: Path, claim: dict) -> dict:
    """Pulse with the target labels complemented, against an equal-edit control and ordinary
    training, per parent at 20,000 updates.

    The equal-edit control flips one context label per row and keeps the target. The
    one-sided probability against ordinary training asks whether the reversed pulse
    suppresses acquisition below it.
    """
    parents = load_json(root, _artifact(claim))["per_parent"]
    reversed_arm = "anti_target_k10_w50"
    arms = {"equal_edit": "context_flip_sham_k10_w50", "ordinary": "baseline_w50"}
    out: dict = {
        "n_parents": len(parents),
        "acquired_reversed": sum(p[reversed_arm]["acquired_by_20000"] for p in parents),
        "unchanged_from_10000_to_20000": all(
            p[arm]["acquired_by_10000"] == p[arm]["acquired_by_20000"]
            for p in parents
            for arm in (reversed_arm, *arms.values())
        ),
    }
    for name, arm in arms.items():
        values = [
            Fraction(int(p[reversed_arm]["acquired_by_20000"]) - int(p[arm]["acquired_by_20000"]))
            for p in parents
        ]
        effect = _contrast(values)
        positive, negative, _tied = effect["signs"]
        untied = positive + negative
        out[f"acquired_{name}"] = sum(p[arm]["acquired_by_20000"] for p in parents)
        out[f"reversed_minus_{name}"] = effect["point"]
        out[f"reversed_minus_{name}_ci95"] = effect["interval"]
        out[f"reversed_only_{name}_only"] = [positive, negative]
        # one-sided: the reversed pulse acquires less often than the other arm
        out[f"reversed_below_{name}_sign_p"] = (
            sum(math.comb(untied, k) for k in range(negative, untied + 1)) / 2**untied
        )
    return out


register("reversed_target", derive_reversed_target)
