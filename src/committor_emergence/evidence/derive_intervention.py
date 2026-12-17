"""Pico-65M and sparse parity interventions."""

from __future__ import annotations

from pathlib import Path

from .derive import (
    fisher_exact_2x2,
    load_json,
    load_rows,
    register,
)

THRESHOLD_SWEEP = ("0.6", "0.8", "1", "1.2", "1.4")


def sustained_acquisition(values: list[float], threshold: float, persistence: int) -> bool:
    """True when `values` stay at or above `threshold` for `persistence` samples."""
    run = 0
    for value in values:
        if value >= threshold:
            run += 1
            if run >= persistence:
                return True
        else:
            run = 0
    return False


def _counts(rows: list[dict[str, str]], cohort: str, column: str) -> tuple[int, int]:
    subset = [row for row in rows if row["cohort"] == cohort]
    return sum(int(row[column]) for row in subset), len(subset)


def derive_pico_intervention(root: Path, claim: dict) -> dict:
    """Recompute the Pico committor curve, threshold sweep, and intervention test."""
    rows = load_rows(root, "intervention/pico_branches.csv")
    summary = load_json(root, "intervention/pico_native_curve_summary.json")

    natural_2000 = _counts(rows, "natural_step2000", "sustained_2")
    natural_3000 = _counts(rows, "natural_step3000", "sustained_2")
    natural_4000 = _counts(rows, "natural_step4000", "sustained_2")
    steered = {
        threshold: _counts(rows, "steer_step3000", f"sustained_{threshold}")
        for threshold in THRESHOLD_SWEEP
    }
    control = {
        threshold: _counts(rows, "control_step3000", f"sustained_{threshold}")
        for threshold in THRESHOLD_SWEEP
    }
    natural_sweep = {
        threshold: _counts(rows, "natural_step3000", f"sustained_{threshold}")
        for threshold in THRESHOLD_SWEEP
    }

    fisher_values = []
    for threshold in THRESHOLD_SWEEP:
        steer_k, steer_n = steered[threshold]
        control_k, control_n = control[threshold]
        fisher_values.append(
            fisher_exact_2x2(
                ((steer_k, steer_n - steer_k), (control_k, control_n - control_k)),
                "greater",
            )
        )

    steer_finals = [float(row["final_drop"]) for row in rows if row["cohort"] == "steer_step3000"]
    control_finals = [
        float(row["final_drop"]) for row in rows if row["cohort"] == "control_step3000"
    ]
    natural_finals = [
        float(row["final_drop"]) for row in rows if row["cohort"] == "natural_step3000"
    ]

    recorded = {
        step: (payload["k"], payload["B"]) for step, payload in summary["checkpoints"].items()
    }

    return {
        "natural_2000": list(natural_2000),
        "natural_3000": list(natural_3000),
        "natural_4000": list(natural_4000),
        "recorded_curve": {step: list(value) for step, value in recorded.items()},
        "derivation_matches_recorded_curve": (
            list(natural_2000) == list(recorded["2000"])
            and list(natural_3000) == list(recorded["3000"])
            and list(natural_4000) == list(recorded["4000"])
        ),
        "steered_1p4": list(steered["1.4"]),
        "control_1p4": list(control["1.4"]),
        "steered_all_thresholds": {threshold: list(value) for threshold, value in steered.items()},
        "control_all_thresholds": {threshold: list(value) for threshold, value in control.items()},
        "natural_3000_all_thresholds": {
            threshold: list(value) for threshold, value in natural_sweep.items()
        },
        "natural_3000_zero_above_0p6": all(
            value[0] == 0 for threshold, value in natural_sweep.items() if threshold != "0.6"
        ),
        "natural_3000_at_0p6": list(natural_sweep["0.6"]),
        "all_thresholds_pass": all(
            steered[threshold][0] == steered[threshold][1] and control[threshold][0] == 0
            for threshold in THRESHOLD_SWEEP
        ),
        "fisher_one_sided": fisher_values[-1],
        "fisher_one_sided_max": max(fisher_values),
        "complete_separation_of_finals": min(steer_finals) > max(control_finals + natural_finals),
        "steer_final_min": min(steer_finals),
        "control_final_max": max(control_finals),
        "natural_final_max": max(natural_finals),
    }


def derive_parity_intervention(root: Path, claim: dict) -> dict:
    """One-parent existence result with the statistic labelled as the code computes it."""
    rows = load_rows(root, "intervention/parity_branches.csv")
    steered = [row for row in rows if row["arm"] == "steered"]
    control = [row for row in rows if row["arm"] == "control"]
    steer_k = sum(int(row["grokked"]) for row in steered)
    control_k = sum(int(row["grokked"]) for row in control)
    table = (
        (steer_k, len(steered) - steer_k),
        (control_k, len(control) - control_k),
    )
    deposited = load_json(root, "intervention/parity_intervention.json")
    return {
        "parents": sorted({row["parent"] for row in rows}),
        "n_parents": len({row["parent"] for row in rows}),
        "steered": [steer_k, len(steered)],
        "control": [control_k, len(control)],
        "fisher_two_sided": fisher_exact_2x2(table, "two-sided"),
        "fisher_one_sided": fisher_exact_2x2(table, "greater"),
        "deposited_fisher_p": deposited["fisher_p"],
        # The deposited pipeline reports the two-sided value; the prose label is
        # corrected without changing the number.
        "deposited_value_is_two_sided": abs(
            fisher_exact_2x2(table, "two-sided") - deposited["fisher_p"]
        )
        < 1e-15,
        "is_single_parent_existence_result": len({row["parent"] for row in rows}) == 1,
    }


def derive_pico_loss_null(root: Path, claim: dict) -> dict:
    """On the released model too, the training loss does not carry fate."""
    payload = load_json(root, "intervention/pico_loss_null_n6.json")
    loss_aucs = [record["loss_auc"] for record in payload["per_fraction"]]
    capability_aucs = [record["capability_auc"] for record in payload["per_fraction"]]
    return {
        "n": payload["B"],
        "context_length": payload["context_length"],
        "checkpoint": payload["ckpt_step"],
        "fate_threshold_nats": payload["fate_rule"]["threshold_nats"],
        "n_acquirers": payload["n_acquirers"],
        "n_non_acquirers": payload["n_non_acquirers"],
        "loss_auc_min": min(loss_aucs),
        "loss_auc_max": max(loss_aucs),
        "capability_auc_min": min(capability_aucs),
        "capability_auc_max": max(capability_aucs),
        "loss_never_beats_chance": max(loss_aucs) < 0.5,
        "capability_always_beats_chance": min(capability_aucs) > 0.5,
        "capability_beats_loss_everywhere": all(
            capability > loss for capability, loss in zip(capability_aucs, loss_aucs, strict=True)
        ),
    }


register("pico_intervention", derive_pico_intervention)
register("parity_intervention", derive_parity_intervention)
register("pico_loss_null", derive_pico_loss_null)
