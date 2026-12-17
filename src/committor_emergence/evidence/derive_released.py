"""Released-model scaling, population incidence and K2 overlay."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .derive import (
    load_json,
    load_rows,
    pearson,
    r_squared,
    register,
    spearman,
)

RELEASED_SCOPE = {
    "polypythias": "population_incidence",
    "pythia_size_onset": "size_onset_prediction",
    "datadecide_size_onset": "size_onset_prediction",
    "pythia_6p9b_12b_curves": "single_trajectory_onset",
    "k2_65b": "single_trajectory_onset",
    "olmo2": "single_trajectory_onset",
    "pico_65m": "checkpoint_branched",
}


def _power_law_fit(sizes, onsets):
    log_sizes = [math.log10(size) for size in sizes]
    log_onsets = [math.log10(onset) for onset in onsets]
    n = len(sizes)
    mean_x = sum(log_sizes) / n
    mean_y = sum(log_onsets) / n
    slope = sum(
        (x - mean_x) * (y - mean_y) for x, y in zip(log_sizes, log_onsets, strict=True)
    ) / sum((x - mean_x) ** 2 for x in log_sizes)
    intercept = mean_y - slope * mean_x
    predicted = [slope * x + intercept for x in log_sizes]
    return slope, intercept, r_squared(log_onsets, predicted)


def derive_pythia_scaling(root: Path, claim: dict) -> dict:
    """Refit the Pythia size-onset law from the raw grid and re-run the held-out split."""
    metrics = load_json(root, "released/onset_scaling_metrics.json")
    result = {}
    for ladder in ("standard", "deduped"):
        payload = metrics[ladder]
        sizes = payload["sizes"]
        onsets = payload["onsets"]
        exponent, intercept, r2 = _power_law_fit(sizes, onsets)

        # Held-out split: fit on models up to 2.8B, predict 6.9B and 12B.
        train = [(s, o) for s, o in zip(sizes, onsets, strict=True) if s <= 2.8e9]
        heldout = [(s, o) for s, o in zip(sizes, onsets, strict=True) if s > 2.8e9]
        slope, offset, _r2 = _power_law_fit([s for s, _o in train], [o for _s, o in train])
        factors = []
        null_factors = []
        mean_train_onset = sum(o for _s, o in train) / len(train)
        for size, onset in heldout:
            predicted = 10 ** (slope * math.log10(size) + offset)
            factors.append(max(predicted / onset, onset / predicted))
            null_factors.append(max(mean_train_onset / onset, onset / mean_train_onset))
        prefix = "" if ladder == "standard" else "dedup_"
        result[f"exponent_{ladder}"] = exponent
        result[f"r2_{ladder}"] = r2
        result[f"{prefix}heldout_sizes"] = [int(size) for size, _o in heldout]
        result[f"{prefix}heldout_error_factors"] = factors
        result[f"{prefix}null_error_factors"] = null_factors
        result[f"{prefix}beats_null"] = all(
            factor < null for factor, null in zip(factors, null_factors, strict=True)
        )
    result["heldout_sizes"] = result["heldout_sizes"]
    result["max_heldout_error_factor"] = max(result["heldout_error_factors"])
    result["seed_onset_cv_14m_percent"] = metrics["seed_onset_CV_percent"]["14000000"]
    result["seed_onset_cv_410m_percent"] = metrics["seed_onset_CV_percent"]["410000000"]
    result["seed_scatter_shrinks_with_scale"] = (
        result["seed_onset_cv_410m_percent"] < result["seed_onset_cv_14m_percent"]
    )
    return result


def derive_subbillion_extrapolation(root: Path, claim: dict) -> dict:
    """Fit on the sizes up to 1B and predict the four larger models."""
    metrics = load_json(root, "released/onset_scaling_metrics.json")
    result = {}
    for ladder in ("standard", "deduped"):
        pairs = list(zip(metrics[ladder]["sizes"], metrics[ladder]["onsets"], strict=True))
        train = [(s, o) for s, o in pairs if s <= 1e9]
        heldout = [(s, o) for s, o in pairs if s > 1e9]
        slope, offset, _r2 = _power_law_fit([s for s, _o in train], [o for _s, o in train])
        # size-blind null: the geometric mean of the fitted onsets
        null_onset = 10 ** (sum(math.log10(o) for _s, o in train) / len(train))
        factors = []
        null_factors = []
        for size, onset in heldout:
            predicted = 10 ** (slope * math.log10(size) + offset)
            factors.append(max(predicted / onset, onset / predicted))
            null_factors.append(max(null_onset / onset, onset / null_onset))
        prefix = "" if ladder == "standard" else "dedup_"
        result[f"{prefix}fit_sizes"] = [int(size) for size, _o in train]
        result[f"{prefix}heldout_sizes"] = [int(size) for size, _o in heldout]
        result[f"{prefix}heldout_error_factors"] = factors
        result[f"{prefix}null_error_factors"] = null_factors
        result[f"{prefix}beats_null"] = all(
            factor < null for factor, null in zip(factors, null_factors, strict=True)
        )
    return result


def _parameter_count(label: str) -> float:
    value = float(label[:-1])
    return value * (1e9 if label.endswith("B") else 1e6)


def derive_datadecide_scaling(root: Path, claim: dict) -> dict:
    """Token-space replication on an independent laboratory, recipe, and codebase."""
    payload = load_json(root, "released/datadecide_onset_results.json")
    recipe = payload["recipes"]["DCLM-Baseline"]
    task = recipe["tasks"][recipe["headline_task"]]["tokens"]
    diagnostics = task["diag"]

    usable = {label: record for label, record in diagnostics.items() if record["onset"] is not None}
    # A run whose token budget is smaller than that of a smaller model is
    # truncated before its own onset can be observed reliably.
    non_truncated = {
        label: record
        for label, record in usable.items()
        if all(
            record["final_tokens"] >= other["final_tokens"]
            for name, other in usable.items()
            if _parameter_count(name) < _parameter_count(label)
        )
    }
    ordered = sorted(non_truncated, key=_parameter_count)
    sizes = [_parameter_count(label) for label in ordered]
    onsets = [non_truncated[label]["onset"] for label in ordered]
    exponent, _intercept, r2 = _power_law_fit(sizes, onsets)

    train = [(s, o) for s, o in zip(sizes, onsets, strict=True) if s < 1e9]
    heldout = [(s, o) for s, o in zip(sizes, onsets, strict=True) if s >= 1e9]
    slope, offset, _r = _power_law_fit([s for s, _o in train], [o for _s, o in train])
    mean_train_onset = sum(o for _s, o in train) / len(train)
    factors = []
    null_factors = []
    for size, onset in heldout:
        predicted = 10 ** (slope * math.log10(size) + offset)
        factors.append(max(predicted / onset, onset / predicted))
        null_factors.append(max(mean_train_onset / onset, onset / mean_train_onset))

    return {
        "headline_task": recipe["headline_task"],
        "axis": task["xaxis"],
        "n_usable_sizes": len(usable),
        "n_non_truncated_sizes": len(ordered),
        "non_truncated_labels": ordered,
        "truncated_labels": sorted(set(usable) - set(ordered), key=_parameter_count),
        "exponent": exponent,
        "r2": r2,
        "spearman_size_onset": spearman(sizes, onsets),
        "heldout_sizes": [int(size) for size, _o in heldout],
        "heldout_error_factors": factors,
        "null_error_factors": null_factors,
        "beats_null": all(
            factor < null for factor, null in zip(factors, null_factors, strict=True)
        ),
        "exponent_differs_from_pythia": abs(exponent - 0.15) > 0.2,
    }


def derive_population_incidence(root: Path, claim: dict) -> dict:
    """PolyPythias gives population cumulative incidence, not a branched committor."""
    payload = load_json(root, "released/polypythias_committor_stats.json")
    per_size = payload["per_size"]
    sizes = sorted(per_size, key=lambda name: float(name.rstrip("m")))
    return {
        "capability": payload["capability"],
        "n_rows": payload["n_rows"],
        "sizes": sizes,
        "n_sizes": len(sizes),
        "seeds_per_size": {size: per_size[size]["n_seeds"] for size in sizes},
        "total_seeds": sum(per_size[size]["n_seeds"] for size in sizes),
        "frac_acquired_by_end": {size: per_size[size]["frac_acquired_by_end"] for size in sizes},
        "all_sizes_fully_acquire": all(
            per_size[size]["frac_acquired_by_end"] == 1.0 for size in sizes
        ),
        "onset_median_steps": {size: per_size[size]["onset_median_step"] for size in sizes},
        "scope": RELEASED_SCOPE["polypythias"],
        "is_checkpoint_branched": False,
    }


def derive_released_breadth(root: Path, claim: dict) -> dict:
    """K2 and OLMo-2 onset overlay (descriptive)."""
    k2 = load_json(root, "released/k2_analysis.json")
    fits = load_json(root, "released/rescale_fits.json")
    loso = fits["loso"]
    return {
        "k2_checkpoints_65b": k2["n_checkpoints_65b"],
        "k2_checkpoints_v2": k2["n_checkpoints_k2v2"],
        "k2_core_benchmarks": len(k2["benchmarks_used_core"]),
        "k2_core_pooled_r2": k2["core_aggregate"]["mean_cross_run_pooled_r2_vs_sigmoid"],
        "k2_min_core_pooled_r2": k2["core_aggregate"]["min_cross_run_pooled_r2_vs_sigmoid"],
        "scale_span_65b_over_14m": k2["scale_ladder"]["span_65b_over_14m"],
        "loso_families": sorted(loso),
        "loso_r2": {family: loso[family]["r2_master"] for family in sorted(loso)},
        # Leave-one-family-out reproduces the held-out family at essentially its
        # own self fit, so the overlay transfers no quantitative law.
        "loso_matches_self_fit": all(
            abs(loso[family]["r2_master"] - loso[family]["r2_paramfree"]) < 1e-6 for family in loso
        ),
        "rescaling_transfer_is_vacuous": True,
        "scope": RELEASED_SCOPE["k2_65b"],
        "is_checkpoint_branched": False,
    }


def derive_released_scope(root: Path, claim: dict) -> dict:
    """Every released result carries exactly one evidence class."""
    scope = dict(RELEASED_SCOPE)
    return {
        **scope,
        "classes": sorted(set(scope.values())),
        "checkpoint_branched_systems": sorted(
            name for name, value in scope.items() if value == "checkpoint_branched"
        ),
    }


def derive_master_curve(root: Path, claim: dict) -> dict:
    """Controlled-system threshold sweep collapse, reported as a within-scope fit."""
    metrics = load_json(root, "released/loso_metrics.json")["loso"]
    systems = sorted(metrics)
    r2_values = [metrics[system]["loso_R2"] for system in systems]
    return {
        "systems": systems,
        "n_systems": len(systems),
        "loso_r2": {system: metrics[system]["loso_R2"] for system in systems},
        "min_loso_r2": min(r2_values),
        "loso_equals_self_fit": all(
            abs(metrics[system]["loso_R2"] - metrics[system]["self_R2"]) < 5e-3
            for system in systems
        ),
    }


DATADECIDE_BOOT_SEED = 20260805
DATADECIDE_BOOT_DRAWS = 10_000
DATADECIDE_TASKS = 10


def derive_datadecide_split(root: Path, claim: dict) -> dict:
    """How often three released DataDecide runs of one recipe split on acquiring a task.

    A task cell splits when one or two of the three runs acquire the endpoint by the
    horizon. The unit is the (size, recipe) run triple; intervals resample whole recipes.
    """
    rows = load_rows(root, "released/datadecide_run_triples.csv")
    split_tasks = [int(r["n_split_tasks"]) for r in rows]
    corpora = sorted({r["data"] for r in rows})
    sums = np.zeros((len(corpora), 2))
    counts = np.zeros(len(corpora))
    for r in rows:
        index = corpora.index(r["data"])
        sums[index] += [float(r["split_fraction"]), int(r["any_split"])]
        counts[index] += 1
    draws = np.random.default_rng(DATADECIDE_BOOT_SEED).integers(
        0, len(corpora), size=(DATADECIDE_BOOT_DRAWS, len(corpora))
    )
    resampled = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None]
    split_ci = np.quantile(resampled[:, 0], [0.025, 0.975])
    any_ci = np.quantile(resampled[:, 1], [0.025, 0.975])
    sizes = list(dict.fromkeys(r["params"] for r in rows))
    by_size = {
        size: [split for r, split in zip(rows, split_tasks, strict=True) if r["params"] == size]
        for size in sizes
    }
    size_split = [sum(v) / (DATADECIDE_TASKS * len(v)) for v in by_size.values()]
    largest = [float(r["acquisition_prevalence"]) for r in rows if r["params"] == "1B"]
    return {
        "run_triples": len(rows),
        "recipes": len(corpora),
        "sizes": len(sizes),
        "task_cells": DATADECIDE_TASKS * len(rows),
        "split_cells": sum(split_tasks),
        "split_fraction": sum(split_tasks) / (DATADECIDE_TASKS * len(rows)),
        "split_fraction_ci95": [float(v) for v in split_ci],
        "triples_with_any_split": sum(int(r["any_split"]) for r in rows),
        "any_split_fraction": sum(int(r["any_split"]) for r in rows) / len(rows),
        "any_split_fraction_ci95": [float(v) for v in any_ci],
        "peak_split_size": sizes[size_split.index(max(size_split))],
        "peak_split_fraction": max(size_split),
        "split_fraction_1b": size_split[sizes.index("1B")],
        "acquisition_prevalence_1b": sum(largest) / len(largest),
    }


register("pythia_scaling", derive_pythia_scaling)
register("datadecide_scaling", derive_datadecide_scaling)
register("subbillion_extrapolation", derive_subbillion_extrapolation)
register("population_incidence", derive_population_incidence)
register("released_breadth", derive_released_breadth)
register("released_scope", derive_released_scope)
register("master_curve", derive_master_curve)
register("datadecide_split", derive_datadecide_split)

__all__ = [
    "RELEASED_SCOPE",
    "derive_datadecide_scaling",
    "derive_master_curve",
    "derive_population_incidence",
    "derive_pythia_scaling",
    "derive_released_breadth",
    "derive_released_scope",
    "derive_subbillion_extrapolation",
    "pearson",
]
