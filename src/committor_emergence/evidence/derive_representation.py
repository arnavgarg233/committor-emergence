"""Representation probe and its training-fraction check."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .derive import auc, load_json, load_rows, register

BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 20260802
PERMUTATION_DRAWS = 5_000
PERMUTATION_SEED = 20260720


def _cluster_bootstrap_ci(
    scores: list[float], labels: list[int], clusters: list[str]
) -> tuple[float, float]:
    unique = sorted(set(clusters))
    index_by_cluster = {name: [] for name in unique}
    for index, name in enumerate(clusters):
        index_by_cluster[name].append(index)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    values = []
    for _ in range(BOOTSTRAP_DRAWS):
        picked = rng.integers(0, len(unique), size=len(unique))
        indices = [index for slot in picked for index in index_by_cluster[unique[slot]]]
        draw_labels = [labels[index] for index in indices]
        if len(set(draw_labels)) < 2:
            continue
        values.append(auc([scores[index] for index in indices], draw_labels))
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def _label_permutation_p(scores: list[float], labels: list[int]) -> float:
    rng = np.random.default_rng(PERMUTATION_SEED)
    observed = auc(scores, labels)
    permuted = np.array(labels)
    count = 0
    for _ in range(PERMUTATION_DRAWS):
        rng.shuffle(permuted)
        if auc(scores, permuted.tolist()) >= observed:
            count += 1
    return (count + 1) / (PERMUTATION_DRAWS + 1)


def _paired_increment_p(
    base_scores: list[float], full_scores: list[float], labels: list[int]
) -> float:
    rng = np.random.default_rng(PERMUTATION_SEED)
    observed = auc(full_scores, labels) - auc(base_scores, labels)
    permuted = np.array(labels)
    count = 0
    for _ in range(PERMUTATION_DRAWS):
        rng.shuffle(permuted)
        draw = permuted.tolist()
        if auc(full_scores, draw) - auc(base_scores, draw) >= observed:
            count += 1
    return (count + 1) / (PERMUTATION_DRAWS + 1)


def derive_llps(root: Path, claim: dict) -> dict:
    """Recompute the representation-probe transfer result and its confound controls."""
    payload = load_json(root, "representation/llps_results.json")
    full = payload["scenarios"]["full_grid"]
    earliest = payload["scenarios"]["step500_only"]
    train_frac_alone = payload["train_frac_controls"]["train_frac_alone"]
    train_frac_plus = payload["train_frac_controls"]["train_frac_plus_LLPS_full"]
    fixed = payload["controlled_frac20"]["full"]

    scores = full["test_scores"]
    labels = full["test_labels"]
    # `test_clusters` lists the distinct initialization clusters; the per-run
    # assignment comes from the deposited run feature table.
    cluster_of = {
        row["run_id"]: row["cluster_id"]
        for row in load_rows(root, "representation/llps_run_features.csv")
    }
    clusters = [cluster_of[run_id] for run_id in full["test_run_ids"]]
    if sorted(set(clusters)) != sorted(str(name) for name in full["test_clusters"]):
        raise ValueError("per-run cluster assignment does not match the deposited set")

    ci_lo, ci_hi = _cluster_bootstrap_ci(scores, labels, clusters)
    null_p = _label_permutation_p(scores, labels)
    incremental_p = _paired_increment_p(
        train_frac_alone["test_scores"], train_frac_plus["test_scores"], labels
    )

    return {
        "n_runs": len(scores),
        "n_clusters": len(set(clusters)),
        "largest_cluster": max(clusters.count(name) for name in set(clusters)),
        "n_positive": sum(labels),
        "auc": auc(scores, labels),
        "auc_matches_deposited": abs(auc(scores, labels) - full["transfer_auc"]) < 1e-12,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "ci_excludes_chance": ci_lo > 0.5,
        "transfer_null_p": null_p,
        "train_frac_auc": auc(train_frac_alone["test_scores"], train_frac_alone["test_labels"]),
        "residual_auc": auc(train_frac_plus["test_scores"], train_frac_plus["test_labels"]),
        "incremental_auc": auc(train_frac_plus["test_scores"], labels)
        - auc(train_frac_alone["test_scores"], labels),
        "incremental_p": incremental_p,
        "fixed_fraction_auc": auc(fixed["test_scores"], fixed["test_labels"]),
        "fixed_fraction_n": len(fixed["test_scores"]),
        "earliest_checkpoint_only_auc": auc(earliest["test_scores"], earliest["test_labels"]),
        "single_checkpoint_is_not_the_signal": auc(earliest["test_scores"], earliest["test_labels"])
        < 0.5,
        "contaminated_dropped": payload["inventory"]["inventory_drops"][
            "contaminated_checkpoint_at_or_after_grok"
        ],
        "censored_dropped": payload["inventory"]["inventory_drops"]["fate_censored_before_60000"],
    }


register("llps", derive_llps)
