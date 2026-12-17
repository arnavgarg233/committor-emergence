"""Action selection and Pythia 14M restart waves."""

from __future__ import annotations

import itertools
import math
from collections import Counter
from fractions import Fraction
from pathlib import Path

from .derive import load_json, register


def _artifact(claim: dict, index: int = 0) -> str:
    declared = claim["artifacts"][index]
    return declared.split(":", 1)[1] if ":" in declared else declared


def exact_percentile_bootstrap(values: list[Fraction]) -> list[float]:
    """Exact 95 percent percentile interval for the mean of whole-parent values."""
    n = len(values)
    if n == 0:
        raise ValueError("bootstrap needs at least one value")
    scale = 1
    for value in values:
        scale = math.lcm(scale, value.denominator)
    support: Counter[int] = Counter()
    for value in values:
        numerator = value * scale
        support[int(numerator)] += 1
    sums: dict[int, int] = {0: 1}
    for _ in range(n):
        folded: dict[int, int] = {}
        for partial, ways in sums.items():
            for step, multiplicity in support.items():
                key = partial + step
                folded[key] = folded.get(key, 0) + ways * multiplicity
        sums = folded
    ordered = sorted(sums.items())
    total = n**n
    cumulative: list[int] = []
    running = 0
    for _, count in ordered:
        running += count
        cumulative.append(running)

    def order_statistic(rank: int) -> int:
        low, high = 0, len(ordered) - 1
        while low < high:
            middle = (low + high) // 2
            if cumulative[middle] > rank:
                high = middle
            else:
                low = middle + 1
        return ordered[low][0]

    bounds = []
    for probability in (Fraction(25, 1000), Fraction(975, 1000)):
        position = Fraction(total - 1) * probability
        floor_index = position.numerator // position.denominator
        fraction_part = position - floor_index
        low_value = order_statistic(floor_index)
        high_value = low_value if fraction_part == 0 else order_statistic(floor_index + 1)
        interpolated = low_value + fraction_part * (high_value - low_value)
        bounds.append(float(interpolated / (scale * n)))
    return bounds


def _first(actions: list[str], scores: dict[str, float], *, maximum: bool) -> str:
    target = max(scores.values()) if maximum else min(scores.values())
    return next(action for action in actions if scores[action] == target)


def _contrast(values: list[Fraction]) -> dict:
    return {
        "point": float(sum(values) / len(values)),
        "interval_95": exact_percentile_bootstrap(values),
        "positive_parents": sum(value > 0 for value in values),
        "negative_parents": sum(value < 0 for value in values),
        "tied_parents": sum(value == 0 for value in values),
    }


def derive_action_selection(root: Path, claim: dict) -> dict:
    """Recompute within-parent action selection from per-parent action records."""
    payload = load_json(root, _artifact(claim))
    actions = list(payload["protocol"]["actions_in_fixed_tie_order"])
    parents = payload["per_parent"]
    pooled: Counter[str] = Counter()
    rows = []
    for record in parents:
        entries = record["actions"]
        scores = {action: float(entries[action]["score"]) for action in actions}
        losses = {action: float(entries[action]["endpoint_loss"]) for action in actions}
        branches = {int(entries[action]["heldout_branches"]) for action in actions}
        if len(branches) != 1:
            raise ValueError("held-out branch count differs across actions")
        held_out = branches.pop()
        conversions = {action: int(entries[action]["heldout_conversions"]) for action in actions}
        for action in actions:
            pooled[action] += conversions[action]
        rows.append(
            {
                "parent": record["parent"],
                "held_out": held_out,
                "conversions": conversions,
                "selected": _first(actions, scores, maximum=True),
                "worst": _first(actions, scores, maximum=False),
                "endpoint_loss": _first(actions, losses, maximum=False),
                "recorded_selected": record["argmax_action"],
                "recorded_selected_conversions": int(record["selected_heldout_conversions"]),
            }
        )
    best_fixed = max(actions, key=lambda action: (pooled[action], -actions.index(action)))
    n_parents = len(rows)
    held_out = rows[0]["held_out"]
    selected_total = sum(row["conversions"][row["selected"]] for row in rows)
    worst_total = sum(row["conversions"][row["worst"]] for row in rows)
    endpoint_total = sum(row["conversions"][row["endpoint_loss"]] for row in rows)
    sham_total = sum(sum(row["conversions"].values()) for row in rows)
    sham_branches = n_parents * held_out * len(actions)

    def rate(row: dict, action: str) -> Fraction:
        return Fraction(row["conversions"][action], row["held_out"])

    def sham(row: dict) -> Fraction:
        return Fraction(sum(row["conversions"].values()), row["held_out"] * len(actions))

    selected_minus_sham = [rate(row, row["selected"]) - sham(row) for row in rows]
    worst_minus_sham = [rate(row, row["worst"]) - sham(row) for row in rows]
    endpoint_minus_sham = [rate(row, row["endpoint_loss"]) - sham(row) for row in rows]
    selected_minus_endpoint = [
        rate(row, row["selected"]) - rate(row, row["endpoint_loss"]) for row in rows
    ]
    selected_minus_best_fixed = [rate(row, row["selected"]) - rate(row, best_fixed) for row in rows]
    return {
        "n_parents": n_parents,
        "held_out_branches_per_action": held_out,
        "selected_conversions": selected_total,
        "selected_branches": n_parents * held_out,
        "sham_conversions": sham_total,
        "sham_branches": sham_branches,
        "worst_conversions": worst_total,
        "endpoint_loss_conversions": endpoint_total,
        "best_fixed_action": best_fixed,
        "best_fixed_conversions": pooled[best_fixed],
        "selected_minus_sham": _contrast(selected_minus_sham),
        "worst_minus_sham": _contrast(worst_minus_sham),
        "endpoint_loss_minus_sham": _contrast(endpoint_minus_sham),
        "selected_minus_endpoint_loss": _contrast(selected_minus_endpoint),
        "selected_ties_best_fixed_on_all_parents": all(
            value == 0 for value in selected_minus_best_fixed
        ),
        "recorded_selection_consistent": all(
            row["selected"] == row["recorded_selected"]
            and row["conversions"][row["selected"]] == row["recorded_selected_conversions"]
            for row in rows
        ),
        "recorded_totals_consistent": (
            int(payload["selected_action"]["conversions"]) == selected_total
            and int(payload["sham_comparator"]["nested_conversions"]) == sham_total
        ),
    }


def derive_action_oracle(root: Path, claim: dict) -> dict:
    """Per-parent best action on the held-out branches against the best fixed action."""
    cohorts = []
    for index in range(len(claim["artifacts"])):
        payload = load_json(root, _artifact(claim, index))
        actions = list(payload["protocol"]["actions_in_fixed_tie_order"])
        pooled: Counter[str] = Counter()
        oracle = 0
        branches = 0
        for record in payload["per_parent"]:
            conversions = {
                action: int(record["actions"][action]["heldout_conversions"]) for action in actions
            }
            pooled.update(conversions)
            oracle += max(conversions.values())
            branches += int(record["actions"][actions[0]]["heldout_branches"])
        best = max(actions, key=lambda action: (pooled[action], -actions.index(action)))
        cohorts.append(
            {
                "parents": len(payload["per_parent"]),
                "branches": branches,
                "oracle": oracle,
                "best": best,
                "best_conversions": pooled[best],
            }
        )
    return {
        "parents": [row["parents"] for row in cohorts],
        "held_out_branches": [row["branches"] for row in cohorts],
        "oracle_conversions": [row["oracle"] for row in cohorts],
        "best_fixed_action": [row["best"] for row in cohorts],
        "best_fixed_conversions": [row["best_conversions"] for row in cohorts],
        "oracle_gain": [row["oracle"] - row["best_conversions"] for row in cohorts],
    }


def exact_homogeneity(row_totals: list[int], row_events: list[int]) -> Fraction:
    """Two-sided Fisher-Freeman-Halton conditional exact test in rational arithmetic."""
    grand = sum(row_totals)
    margin = sum(row_events)
    denominator = math.comb(grand, margin)
    observed = math.prod(math.comb(n, k) for n, k in zip(row_totals, row_events, strict=True))
    included = 0
    for candidate in itertools.product(*(range(n + 1) for n in row_totals)):
        if sum(candidate) != margin:
            continue
        weight = math.prod(math.comb(n, k) for n, k in zip(row_totals, candidate, strict=True))
        if weight <= observed:
            included += weight
    return Fraction(included, denominator)


def _wave_rows(payload: dict) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = {}
    for branch in payload["branches"]:
        grouped.setdefault(int(branch["parent_seed"]), []).append(branch)
    return dict(sorted(grouped.items()))


def _summary(grouped: dict[int, list[dict]]) -> dict:
    totals = [len(rows) for rows in grouped.values()]
    events = [sum(bool(row["event_at_endpoint"]) for row in rows) for rows in grouped.values()]
    clusters = [
        [
            min(float(row["endpoint_score_nats"]) for row in rows),
            max(float(row["endpoint_score_nats"]) for row in rows),
        ]
        for rows in grouped.values()
    ]
    ordered = sorted(clusters)
    disjoint = all(ordered[i][1] < ordered[i + 1][0] for i in range(len(ordered) - 1))
    p_value = exact_homogeneity(totals, events)
    return {
        "parent_seeds": list(grouped),
        "row_totals": totals,
        "row_events": events,
        "clusters": clusters,
        "clusters_disjoint": disjoint,
        "max_within_parent_range": max(high - low for low, high in clusters),
        "homogeneity_p": float(p_value),
        "homogeneity_fraction": f"{p_value.numerator}/{p_value.denominator}",
    }


def derive_pythia_restarts(root: Path, claim: dict) -> dict:
    """Recompute per-parent restart outcomes for one wave, with the cross-wave check."""
    payload = load_json(root, _artifact(claim, 0))
    grouped = _wave_rows(payload)
    result = _summary(grouped)
    thresholds = {float(row["threshold_nats"]) for rows in grouped.values() for row in rows}
    endpoints = {int(row["ended_at_global_step"]) for rows in grouped.values() for row in rows}
    if len(thresholds) != 1 or len(endpoints) != 1:
        raise ValueError("branches disagree on threshold or endpoint step")
    result["threshold_nats"] = thresholds.pop()
    result["endpoint_step"] = endpoints.pop()
    result["n_branches"] = sum(result["row_totals"])
    result["all_events_below_threshold"] = all(
        (float(row["endpoint_score_nats"]) <= result["threshold_nats"])
        == bool(row["event_at_endpoint"])
        for rows in grouped.values()
        for row in rows
    )
    if len(claim["artifacts"]) > 1:
        reference = _wave_rows(load_json(root, _artifact(claim, 1)))
        reference_clusters = {
            seed: (
                min(float(row["endpoint_score_nats"]) for row in rows),
                max(float(row["endpoint_score_nats"]) for row in rows),
            )
            for seed, rows in reference.items()
        }
        distances = []
        for seed, rows in grouped.items():
            low, high = reference_clusters[seed]
            for row in rows:
                value = float(row["endpoint_score_nats"])
                distances.append(
                    0.0 if low <= value <= high else min(abs(value - low), abs(value - high))
                )
        pooled_totals = [len(reference[seed]) + len(grouped[seed]) for seed in grouped]
        pooled_events = [
            sum(bool(row["event_at_endpoint"]) for row in reference[seed])
            + sum(bool(row["event_at_endpoint"]) for row in grouped[seed])
            for seed in grouped
        ]
        pooled = exact_homogeneity(pooled_totals, pooled_events)
        result["max_distance_to_reference_cluster"] = max(distances)
        result["branches_inside_reference_cluster"] = sum(distance == 0.0 for distance in distances)
        result["pooled_row_totals"] = pooled_totals
        result["pooled_row_events"] = pooled_events
        result["pooled_homogeneity_p"] = float(pooled)
        result["pooled_homogeneity_fraction"] = f"{pooled.numerator}/{pooled.denominator}"
    return result


register("action_selection", derive_action_selection)
register("action_oracle", derive_action_oracle)
register("pythia_restarts", derive_pythia_restarts)
