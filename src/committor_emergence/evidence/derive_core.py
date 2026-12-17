"""Held-out forecasts, calibration, loss comparison and fate cells."""

from __future__ import annotations

import math
from pathlib import Path

from .derive import (
    auc,
    brier,
    load_json,
    load_rows,
    register,
)


def derive_core_forecast(root: Path, claim: dict) -> dict:
    """Recompute pooled and per-system forecast quality from the 93 normalized rows."""
    rows = load_rows(root, "core/forecast_rows.csv")
    scores = [float(row["forecast_q"]) for row in rows]
    labels = [int(row["outcome"]) for row in rows]
    systems = sorted({row["system"] for row in rows})

    per_system_auc = {}
    for system in systems:
        subset = [row for row in rows if row["system"] == system]
        per_system_auc[system] = auc(
            [float(row["forecast_q"]) for row in subset],
            [int(row["outcome"]) for row in subset],
        )

    return {
        "pooled_n": len(rows),
        "pooled_positives": sum(labels),
        "pooled_auc": auc(scores, labels),
        "pooled_brier": brier(scores, labels),
        "pooled_base_rate": sum(labels) / len(labels),
        "n_systems": len(systems),
        "systems": systems,
        "min_system_auc": min(per_system_auc.values()),
        "per_system_auc": per_system_auc,
    }


def derive_forecast_beats_baselines(root: Path, claim: dict) -> dict:
    """The forecast must beat the constant and base-rate Brier baselines."""
    forecast = derive_core_forecast(root, claim)
    base_rate = forecast["pooled_base_rate"]
    rows = load_rows(root, "core/forecast_rows.csv")
    labels = [int(row["outcome"]) for row in rows]
    return {
        "pooled_brier": forecast["pooled_brier"],
        "brier_constant_half": brier([0.5] * len(labels), labels),
        "brier_base_rate": brier([base_rate] * len(labels), labels),
        "beats_constant_half": forecast["pooled_brier"] < brier([0.5] * len(labels), labels),
        "beats_base_rate": forecast["pooled_brier"] < brier([base_rate] * len(labels), labels),
    }


def derive_loss_falsification(root: Path, claim: dict) -> dict:
    """Read the deposited head-to-head rows and recheck the pooled gap consistency."""
    rows = {row["system"]: row for row in load_rows(root, "core/loss_rows.csv")}
    modadd, icl, pooled = rows["modadd"], rows["icl"], rows["POOLED"]
    pooled_q = float(pooled["q_auc"])
    pooled_loss = float(pooled["loss_combined_auc"])
    return {
        "modadd_n": int(modadd["n"]),
        "modadd_q_auc": float(modadd["q_auc"]),
        "modadd_loss_auc": float(modadd["loss_combined_auc"]),
        "icl_n": int(icl["n"]),
        "icl_q_auc": float(icl["q_auc"]),
        "icl_loss_auc": float(icl["loss_combined_auc"]),
        "pooled_n": int(pooled["n"]),
        "pooled_q_auc": pooled_q,
        "pooled_loss_auc": pooled_loss,
        "pooled_gap": float(pooled["gap_point"]),
        "pooled_gap_ci_lo": float(pooled["gap_ci_lo"]),
        "pooled_gap_ci_hi": float(pooled["gap_ci_hi"]),
        "pooled_gap_excludes_zero": float(pooled["gap_ci_lo"]) > 0.0,
        "pooled_auc_difference": pooled_q - pooled_loss,
        "gap_matches_auc_difference_to_3dp": round(float(pooled["gap_point"]), 3)
        == round(pooled_q - pooled_loss, 3),
    }


def derive_nonlumpability(root: Path, claim: dict) -> dict:
    """Lead with the within-observable-cell evidence, not the pooled Markov tail."""
    payload = load_json(root, "core/x16_lumpability_certificate.json")
    cells = load_rows(root, "core/nonlumpability_rows.csv")
    mixed = [row for row in cells if int(row["grok"]) > 0 and int(row["doom"]) > 0]
    within = payload["within_microstate_information"]
    return {
        "n_anchors": payload["n_anchors"],
        "n_grok": payload["n_grok"],
        "non_lumpable_certified": payload["decision"]["non_lumpable_certified"],
        "mixed_cells": len(mixed),
        "mixed_cell_runs": sum(int(row["n"]) for row in mixed),
        "mutual_information_all_bits": within["mi_fate_microstate_all_bits"],
        "mutual_information_mixed_bits": within["mi_fate_microstate_mixed_bits"],
        "sibling_collapse_inits": payload["robustness_sibling_collapse"]["n_independent_inits"],
        "sibling_inits_with_any_grok": payload["robustness_sibling_collapse"][
            "inits_with_any_grok"
        ],
        "leave_one_trajectory_out_available": payload["robustness_loto"]["available"],
    }


def derive_whether_not_when(root: Path, claim: dict) -> dict:
    """Finite empirical non-acquisition in parity, never mathematical permanence."""
    payload = load_json(root, "core/hardening_metrics.json")["check2_whether_vs_when"]
    never = payload["never_acquirers"]
    parity = never["parity"]["by_frac"]
    frac007 = parity["0.07"]
    horizon = frac007["max_horizon_reached"]

    # The comparison regime is the low-data parity ladder, where permanent
    # failures occur; the fastest grok inside that regime sets the multiple.
    hard_regime = [
        time
        for fraction, record in parity.items()
        if record["n_permanent_failures"] > 0
        for time in record["grok_times"]
    ]
    fastest = min(hard_regime)

    sweep = payload["cohort_horizon_sweep"]
    modadd_020 = sweep["modadd_transformer"]["0.2"]["q_at_H"]

    return {
        "parity_frac007_never_grok": frac007["n_never"],
        "parity_frac007_total": frac007["n"],
        "parity_frac007_grok": frac007["n_grok"],
        "parity_horizon_steps": horizon,
        "parity_fastest_grok_hard_regime": fastest,
        "horizon_multiple_of_fastest_grok": round(horizon / fastest),
        "permanent_failures_total": never["_summary"]["total_genuine_permanent_failures"],
        "cohort_runs_total": never["_summary"]["total_runs"],
        "permanent_failures_all_parity": all(
            never[family]["by_frac"][fraction]["n_permanent_failures"] == 0
            for family in ("modadd_mlp", "modadd_transformer")
            for fraction in never[family]["by_frac"]
        ),
        "modadd_frac020_q_at_30000": modadd_020["30000"],
        "modadd_frac020_q_at_80000": modadd_020["80000"],
        "modadd_non_acquirers_are_mostly_delayed": modadd_020["80000"] > modadd_020["30000"],
        "fate_label_stability_half_vs_full": payload["committor_horizon"][
            "frac_states_stable_half_vs_full"
        ],
        "claims_mathematical_permanence": False,
    }


def derive_s5_second_cohort(root: Path, claim: dict) -> dict:
    """Second S5 cohort at training fraction 0.45: forecasts, outcomes and exact probabilities.

    Forecasts are the acquiring fraction of each state's branches and must match the
    forecasts recorded for the same states. Siblings share an initialization, so the
    probability is also given with the initialization as the unit.
    """
    rows = load_rows(root, "core/s5_second_cohort.csv")
    forecasts = [int(r["acquired_branches"]) / int(r["branches"]) for r in rows]
    labels = [int(r["outcome"]) for r in rows]
    recorded = {
        record["file"].removeprefix("S5C_f0.450_").removesuffix("_branches.jsonl"): record[
            "q_at_fracH"
        ]["1.0"]
        for record in load_json(root, "core/hardening_metrics.json")["check2_whether_vs_when"][
            "committor_horizon"
        ]["per_state"]
        if record["file"].startswith("S5C_f0.450_")
    }
    first_cohort = {
        record["file"].removeprefix("S5C_f0.500_").split("_")[1]
        for record in load_json(root, "core/hardening_metrics.json")["check2_whether_vs_when"][
            "committor_horizon"
        ]["per_state"]
        if record["file"].startswith("S5C_f0.500_")
    }
    inits = sorted({r["init"] for r in rows})
    acquiring = sorted({r["init"] for r in rows if r["outcome"] == "1"})
    return {
        "n_states": len(rows),
        "n_acquired": sum(labels),
        "branches": sorted({int(r["branches"]) for r in rows}),
        "forecasts_match_record": recorded
        == {r["state"]: q for r, q in zip(rows, forecasts, strict=True)},
        "auc": auc(forecasts, labels),
        "state_level_p": 1 / math.comb(len(rows), sum(labels)),
        "n_initializations": len(inits),
        "acquiring_initializations": acquiring,
        "initialization_level_p": 1 / math.comb(len(inits), len(acquiring)),
        "initializations_shared_with_fraction_050": sorted(
            {init.removeprefix("init_") for init in inits} & first_cohort
        ),
    }


register("core_forecast", derive_core_forecast)
register("forecast_beats_baselines", derive_forecast_beats_baselines)
register("loss_falsification", derive_loss_falsification)
register("nonlumpability", derive_nonlumpability)
register("whether_not_when", derive_whether_not_when)
register("s5_second_cohort", derive_s5_second_cohort)
