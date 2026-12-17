"""ICL replication, commitment time, modular addition and PolyPythias analyses."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

from ..icl_config import ICLConfig
from ..paths import repository_root
from .derive import (
    auc,
    brier,
    convolve_counts,
    doubled_u,
    exact_u_counts,
    load_json,
    load_rows,
    register,
)

PROTOCOL = json.loads((repository_root() / "configs" / "frontier_protocol.json").read_text())


# small primitives


def free_auc(values: Sequence[float], labels: Sequence[int]) -> float:
    """AUC with free orientation, max(a, 1 - a)."""
    a = auc(values, labels)
    return max(a, 1.0 - a)


def median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    middle = n // 2
    if n % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def ols_slope(points: Sequence[tuple[float, float]]) -> float:
    """Ordinary least squares slope of y on x."""
    xs = [float(x) for x, _ in points]
    ys = [float(y) for _, y in points]
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    denominator = sum((x - mean_x) ** 2 for x in xs)
    if denominator == 0.0:
        return 0.0
    return sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True)) / denominator


def one_sided_sign_p(successes: int, trials: int) -> float:
    """Exact upper-tail sign probability under a fair-sign null."""
    return sum(math.comb(trials, k) for k in range(successes, trials + 1)) / 2**trials


def sustained_crossing(trajectory: Sequence[tuple[int, float]], theta: float) -> int | None:
    """First step at or above `theta` that is never fallen below afterwards."""
    ordered = sorted(trajectory)
    for index, (step, value) in enumerate(ordered):
        if value >= theta and all(later >= theta for _, later in ordered[index:]):
            return step
    return None


# 1. PolyPythias sustained-crossing fate split


def derive_polypythias_split(root: Path, claim: dict) -> dict:
    """Recover the near-threshold seed split from the deposited release table."""
    rule = PROTOCOL["polypythias_split"]
    rows = load_rows(root, rule["artifact"])

    trajectories: dict[tuple[str, str], list[tuple[int, float]]] = {}
    size_order: list[str] = []
    for row in rows:
        key = (row["size"], row["seed"])
        trajectories.setdefault(key, []).append((int(float(row["step"])), float(row["blimp_acc"])))
    for key in trajectories:
        trajectories[key].sort()

    seeds_by_size: dict[str, list[str]] = {}
    for size, seed in trajectories:
        if size not in size_order:
            size_order.append(size)
        seeds_by_size.setdefault(size, []).append(seed)
    # A parameter count orders the sizes; the table's row order does not.
    size_order.sort(key=lambda label: float(label[:-1]))

    grid = list(rule["threshold_grid"])
    split_sizes: list[str] = []
    thresholds: list[float] = []
    acquire_counts: list[int] = []
    seed_counts: list[int] = []
    fractions: list[float] = []
    eligible: dict[str, list[float]] = {}
    never_records: list[dict] = []
    sizes_without_split: list[str] = []

    for size in size_order:
        seeds = sorted(seeds_by_size[size], key=int)
        n = len(seeds)
        eligible_options = []
        for theta in grid:
            acquired = sum(
                sustained_crossing(trajectories[(size, seed)], theta) is not None for seed in seeds
            )
            if n >= 8 and 0 < acquired < n:
                eligible_options.append((theta, acquired))
        eligible[size] = [theta for theta, _ in eligible_options]
        if not eligible_options:
            sizes_without_split.append(size)
            continue
        theta, acquired = min(eligible_options, key=lambda item: (abs(item[1] / n - 0.5), item[0]))
        split_sizes.append(size)
        thresholds.append(theta)
        acquire_counts.append(acquired)
        seed_counts.append(n)
        fractions.append(acquired / n)
        for seed in seeds:
            trajectory = trajectories[(size, seed)]
            if sustained_crossing(trajectory, theta) is not None:
                continue
            plateau = median([value for _, value in trajectory[-5:]])
            slope = ols_slope([(float(step), value) for step, value in trajectory[-6:]]) * 1000.0
            never_records.append(
                {
                    "size": size,
                    "seed": int(seed),
                    "theta": theta,
                    "plateau": plateau,
                    "final": trajectory[-1][1],
                    "final_step": trajectory[-1][0],
                    "tail_slope_per_1k": slope,
                }
            )

    bar = float(rule["flat_tail_bar"])
    max_abs_slope = max(abs(record["tail_slope_per_1k"]) for record in never_records)

    # also recompute the earlier crossing criterion quoted in the appendix
    prior = rule["prior_reconstruction"]
    stats = load_json(root, prior["stats_artifact"])
    absolute_bar = stats["headline_threshold"]["absolute"]
    prior_counts: list[int] = []
    prior_totals: list[int] = []
    for size in split_sizes:
        seeds = sorted(seeds_by_size[size], key=int)
        median_onset = stats["per_size"][size]["onset_median_step"]
        steps = sorted({step for seed in seeds for step, _ in trajectories[(size, seed)]})
        earlier = [step for step in steps if step < median_onset]
        checkpoint = max(earlier)
        prior_counts.append(
            sum(
                1
                for seed in seeds
                if dict(trajectories[(size, seed)]).get(checkpoint, 0.0) >= absolute_bar
            )
        )
        prior_totals.append(len(seeds))

    return {
        "capability": "blimp",
        "n_sizes": len(size_order),
        "total_seeds": sum(len(seeds) for seeds in seeds_by_size.values()),
        "split_sizes": split_sizes,
        "thresholds": thresholds,
        "acquire_counts": acquire_counts,
        "seed_counts": seed_counts,
        "acquire_fractions": fractions,
        "sizes_without_split": sizes_without_split,
        "eligible_thresholds": eligible,
        "n_never_acquirers": len(never_records),
        "max_abs_never_tail_slope_per_1k": max_abs_slope,
        "median_never_tail_slope_per_1k": median(
            [record["tail_slope_per_1k"] for record in never_records]
        ),
        "all_never_tails_flat": max_abs_slope < bar,
        "max_never_final_minus_theta": max(
            record["final"] - record["theta"] for record in never_records
        ),
        "max_never_plateau_minus_theta": max(
            record["plateau"] - record["theta"] for record in never_records
        ),
        "n_never_plateau_at_or_above_theta": sum(
            1 for record in never_records if record["plateau"] >= record["theta"]
        ),
        "never_acquirers": never_records,
        "prior_reconstruction_counts": prior_counts,
        "prior_reconstruction_seed_counts": prior_totals,
        "prior_reconstruction_matches_published": prior_counts == list(prior["published_counts"]),
        "is_checkpoint_branched": False,
        "scope": "observational_seed_ensemble",
    }


# 2. Strict pre-specified in-context-learning diversity control


def derive_icl_diversity_control(root: Path, claim: dict) -> dict:
    """Score the strict matched primary pair, never the best-arm-per-recipient pair."""
    rule = PROTOCOL["icl_diversity_control"]
    payload = load_json(root, rule["artifact"])["patches"]["p8"]
    recipients = payload["recipients"]

    deltas = []
    branch_counts = set()
    for record in recipients:
        deltas.append(float(record["diversity_q"]) - float(record["baseline_q"]))
        branch_counts.add(int(record["B"]))

    wins = sum(1 for delta in deltas if delta > 0.0)
    losses = sum(1 for delta in deltas if delta < 0.0)
    ties = len(deltas) - wins - losses
    effective = wins + losses

    if len(branch_counts) != 1:
        raise ValueError(f"recipients disagree on the branch count: {sorted(branch_counts)}")

    return {
        "n_recipient_dirs": int(payload["n_recipient_dirs"]),
        "n_complete": len(recipients),
        "excluded_incomplete": len(payload["incomplete_seeds"]),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "n_effective": effective,
        "sign_p_drop_ties": one_sided_sign_p(wins, effective),
        "sign_p_ties_against": one_sided_sign_p(wins, len(deltas)),
        "mean_delta": sum(deltas) / len(deltas),
        "median_delta": median(deltas),
        "min_delta": min(deltas),
        "max_delta": max(deltas),
        "branches_per_arm": branch_counts.pop(),
        "estimand": "committor_lift_at_a_treated_parent",
    }


# 3. Prospective competitor field on pooled modular addition


def _percentile(sorted_values: Sequence[float], fraction: float) -> float:
    position = (len(sorted_values) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] * (1 - (position - low)) + sorted_values[high] * (position - low)


def derive_modadd_field_gap(root: Path, claim: dict, source_root: Path | None = None) -> dict:
    """Paired cluster-aware bootstrap of the committor against the competitor field."""
    import numpy

    rule = PROTOCOL["modadd_field_gap"]
    cache = load_json(root, "core/modadd_field_cache.json")
    field = list(cache["meta"]["cheap_panel"]) + list(cache["meta"]["competitors"])
    states = cache["states"]

    seeds = list(range(400, 416))
    primary = [states[f"seed_{seed}"] for seed in seeds]
    sibling = [states[f"seed_{seed}_sib9000"] for seed in seeds]
    pooled = primary + sibling
    clusters = seeds + seeds

    def committor_auc(subset):
        return auc([row["q_hat"] for row in subset], [row["outcome"] for row in subset])

    def field_auc(subset):
        labels = [row["outcome"] for row in subset]
        return max(free_auc([row["metrics"][name] for row in subset], labels) for name in field)

    def point(subset):
        return round(committor_auc(subset), 4), round(field_auc(subset), 4)

    members: dict[int, list[int]] = {}
    for index, cluster in enumerate(clusters):
        members.setdefault(cluster, []).append(index)
    cluster_map = list(members.values())

    generator = numpy.random.default_rng(int(rule["seed"]))
    gaps: list[float] = []
    strictly_beats = 0
    at_least_ties = 0
    for _ in range(int(rule["n_boot"])):
        picks = generator.integers(0, len(cluster_map), size=len(cluster_map))
        indices: list[int] = []
        for choice in picks:
            indices.extend(cluster_map[choice])
        subset = [pooled[index] for index in indices]
        a = committor_auc(subset)
        b = field_auc(subset)
        gaps.append(a - b)
        at_least_ties += a >= b - 1e-12
        strictly_beats += a > b + 1e-12
    gaps.sort()

    pooled_q, pooled_field = point(pooled)
    _, replication_field = point(sibling)
    replication_q, _ = point(sibling)
    primary_q, primary_field = point(primary)

    deposited = None
    if source_root is not None:
        cohort = load_json(Path(source_root), "core/prior_cohort_prospective_analysis.json")
        deposited = cohort["pooled"]["best_metric_auc"]

    ci_low = round(_percentile(gaps, 0.025), 4)
    ci_high = round(_percentile(gaps, 0.975), 4)
    return {
        "pooled_n": len(pooled),
        "n_clusters": len(cluster_map),
        "n_field_metrics": len(field),
        "field_metrics": field,
        "pooled_q_auc": pooled_q,
        "pooled_field_max_auc": pooled_field,
        "pooled_gap": round(pooled_q - pooled_field, 4),
        "primary_gap": round(primary_q - primary_field, 4),
        "replication_gap": round(replication_q - replication_field, 4),
        "replication_is_tie": round(replication_q - replication_field, 4) == 0.0,
        "gap_ci95": [ci_low, ci_high],
        "gap_ci_excludes_zero": ci_low > 0.0,
        "gap_mean": round(sum(gaps) / len(gaps), 4),
        "frac_committor_at_least_ties_field": round(at_least_ties / len(gaps), 4),
        "frac_committor_strictly_beats_field": round(strictly_beats / len(gaps), 4),
        "n_boot": int(rule["n_boot"]),
        "seed": int(rule["seed"]),
        "deposited_pooled_best_metric_auc": deposited,
        "field_max_matches_deposited_panel_max": deposited == pooled_field,
    }


# 4. Early commitment timing with the reversal caveat beside it


def derive_commitment_time(root: Path, claim: dict) -> dict:
    """Seal time, event-anchored lead, and the reversals in the same cohort."""
    rule = PROTOCOL["commitment_time"]
    rows = [
        row
        for row in load_rows(root, rule["artifact"])
        if row["system"] == "modadd" and row["cohort"] == "prior_cohort"
    ]
    parents: dict[str, list[dict]] = {}
    for row in rows:
        parents.setdefault(row["seed"], []).append(row)
    for seed in parents:
        parents[seed].sort(key=lambda row: int(row["t"]))

    grid = sorted({int(row["t"]) for row in rows})
    if grid != list(rule["grid"]):
        raise ValueError(f"cohort grid drifted: {grid}")
    headline = int(rule["headline_time"])

    def seal_step(trajectory: list[dict], direction: str) -> int | None:
        for index, row in enumerate(trajectory):
            held = True
            for later in trajectory[index:]:
                low = float(later["ci_lo"])
                high = float(later["ci_hi"])
                if direction == "grok" and not low > 0.5:
                    held = False
                    break
                if direction == "doom" and not high < 0.5:
                    held = False
                    break
            if held:
                return int(row["t"])
        return None

    acquirer_seeds: list[int] = []
    acquirer_seal: list[int] = []
    acquirer_event: list[int] = []
    acquirer_pct: list[float] = []
    acquirer_lead: list[int] = []
    reversal_seeds: list[int] = []
    reversal_peak: list[float] = []
    reversal_final: list[float] = []
    reversal_event: list[int] = []

    for seed in sorted(parents, key=int):
        trajectory = parents[seed]
        outcome = trajectory[0]["outcome"]
        event_text = trajectory[0]["grok_event_step"]
        event = int(event_text) if event_text else None
        series = [float(row["q"]) for row in trajectory]
        if outcome == "grok":
            step = seal_step(trajectory, "grok")
            if step is None or event is None:
                raise ValueError(f"acquirer {seed} is not sealed or has no event step")
            acquirer_seeds.append(int(seed))
            acquirer_seal.append(step)
            acquirer_event.append(event)
            acquirer_pct.append(100.0 * headline / event)
            acquirer_lead.append(event - headline)
        elif event is not None and max(series) > 0.5 and series[-1] < 0.5:
            reversal_seeds.append(int(seed))
            reversal_peak.append(max(series))
            reversal_final.append(series[-1])
            reversal_event.append(event)

    order = sorted(range(len(acquirer_seeds)), key=lambda i: acquirer_seeds[i])
    acquirer_seeds = [acquirer_seeds[i] for i in order]
    acquirer_seal = [acquirer_seal[i] for i in order]
    acquirer_event = [acquirer_event[i] for i in order]
    acquirer_pct = [acquirer_pct[i] for i in order]
    acquirer_lead = [acquirer_lead[i] for i in order]

    return {
        "n_parents": len(parents),
        "grid": grid,
        "headline_step": headline,
        "n_acquirers": len(acquirer_seeds),
        "acquirer_seeds": acquirer_seeds,
        "acquirer_seal_steps": acquirer_seal,
        "all_acquirers_sealed_by_headline": all(step <= headline for step in acquirer_seal),
        "acquirer_event_steps": acquirer_event,
        "acquirer_pct_of_event": acquirer_pct,
        "pct_range": [min(acquirer_pct), max(acquirer_pct)],
        "acquirer_lead_steps": acquirer_lead,
        "min_lead_steps": min(acquirer_lead),
        "n_reversals": len(reversal_seeds),
        "reversal_seeds": reversal_seeds,
        "reversal_peak_q": reversal_peak,
        "reversal_final_q": reversal_final,
        "reversal_event_steps": reversal_event,
    }


# 5. Independent in-context-learning replication and Brier sharpening


def _icl_cohort(root: Path, relative: str) -> dict:
    payload = load_json(root, relative)
    states = payload["states"]
    forecasts = [state["q_hat"] for state in states]
    labels = [state["outcome"] for state in states]
    base_rate = sum(labels) / len(labels)
    metrics = sorted({name for state in states for name in state["metrics"]})
    metric_auc = {
        name: free_auc([state["metrics"][name] for state in states], labels) for name in metrics
    }
    return {
        "n": len(states),
        "positives": sum(labels),
        "base_rate": base_rate,
        "auc": auc(forecasts, labels),
        "brier": brier(forecasts, labels),
        "base_rate_brier": brier([base_rate] * len(labels), labels),
        "best_metric_auc": max(metric_auc.values()),
        "metric_auc": metric_auc,
        "seeds": sorted(state["init_seed"] for state in states),
        "protocol": payload["protocol"],
        "branch_horizon": payload["branch_horizon"],
    }


def derive_icl_replication(root: Path, claim: dict) -> dict:
    """Recompute both disjoint in-context-learning cohorts from their per-state rows."""
    rule = PROTOCOL["icl_replication"]
    primary = _icl_cohort(root, rule["artifacts"][0])
    replication = _icl_cohort(root, rule["artifacts"][1])
    return {
        "primary_n": primary["n"],
        "replication_n": replication["n"],
        "primary_positives": primary["positives"],
        "replication_positives": replication["positives"],
        "primary_auc": primary["auc"],
        "replication_auc": replication["auc"],
        "primary_brier": primary["brier"],
        "replication_brier": replication["brier"],
        "primary_base_rate_brier": primary["base_rate_brier"],
        "replication_base_rate_brier": replication["base_rate_brier"],
        "primary_best_metric_auc": primary["best_metric_auc"],
        "replication_best_metric_auc": replication["best_metric_auc"],
        "both_sharpen": primary["brier"] < primary["base_rate_brier"]
        and replication["brier"] < replication["base_rate_brier"],
        "both_beat_best_metric": primary["auc"] >= primary["best_metric_auc"]
        and replication["auc"] >= replication["best_metric_auc"],
        "seed_blocks_are_disjoint": not (set(primary["seeds"]) & set(replication["seeds"])),
        "branch_horizon": primary["branch_horizon"],
        "protocol": primary["protocol"],
    }


def _artifact(claim: dict, index: int = 0) -> str:
    declared = claim["artifacts"][index]
    return declared.split(":", 1)[1] if ":" in declared else declared


def _one_sided(scores: list[float], labels: list[int]) -> tuple[int, int]:
    """Assignments at least as extreme as the observed doubled U, and all assignments."""
    counts = exact_u_counts(scores, sum(labels))
    observed = doubled_u(scores, labels)
    return sum(w for u, w in counts.items() if u >= observed), sum(counts.values())


def derive_icl_exact_tests(root: Path, claim: dict) -> dict:
    """Exact permutation probabilities for the two disjoint ICL cohorts, and the observables.

    The committor is oriented in advance (higher means acquisition). Each recorded
    observable is scored with its orientation chosen inside each cohort, and then at one
    orientation held across both cohorts with the cohort as stratum.
    """
    cohorts = [load_json(root, _artifact(claim, i))["states"] for i in range(2)]
    labels = [[s["outcome"] for s in states] for states in cohorts]
    out: dict = {"n": [], "acquired": [], "committor_auc": [], "assignments": [], "p": []}
    joint_extreme, joint_total = 1, 1
    for states, y in zip(cohorts, labels, strict=True):
        q = [s["q_hat"] for s in states]
        extreme, total = _one_sided(q, y)
        joint_extreme *= extreme
        joint_total *= total
        out["n"].append(len(y))
        out["acquired"].append(sum(y))
        out["committor_auc"].append(auc(q, y))
        out["assignments"].append(total)
        out["p"].append(extreme / total)
    out["joint_assignments"] = joint_total
    out["joint_p"] = joint_extreme / joint_total

    observables = sorted(cohorts[0][0]["metrics"])
    best = []
    for states, y in zip(cohorts, labels, strict=True):
        scored = []
        for name in observables:
            higher = auc([s["metrics"][name] for s in states], y)
            scored.append((max(higher, 1 - higher), name, "higher" if higher >= 0.5 else "lower"))
        best.append(max(scored))
    out["observables"] = observables
    out["best_observable_auc"] = [row[0] for row in best]
    out["best_observable"] = [[row[1], row[2]] for row in best]
    orientation = {}
    for name in observables:
        higher = [
            auc([s["metrics"][name] for s in states], y)
            for states, y in zip(cohorts, labels, strict=True)
        ]
        orientation[name] = ["higher" if value >= 0.5 else "lower" for value in higher]
    out["orientation_by_cohort"] = orientation

    fixed = {}
    for name in observables:
        for sign, direction in ((1, "higher"), (-1, "lower")):
            null = {0: 1}
            observed = 0
            attainable = 0
            for states, y in zip(cohorts, labels, strict=True):
                scores = [sign * s["metrics"][name] for s in states]
                null = convolve_counts(null, exact_u_counts(scores, sum(y)))
                observed += doubled_u(scores, y)
                attainable += 2 * sum(y) * (len(y) - sum(y))
            extreme = sum(w for u, w in null.items() if u >= observed)
            fixed[f"{name} {direction}"] = [observed / attainable, extreme / sum(null.values())]
    out["fixed_orientation_auc_p"] = fixed
    top = max(fixed, key=lambda key: fixed[key][0])
    out["best_fixed_orientation"] = top
    out["best_fixed_orientation_auc"] = fixed[top][0]
    out["best_fixed_orientation_p"] = fixed[top][1]
    return out


def derive_visible_accuracy(root: Path, claim: dict) -> dict:
    """Held-out in-context accuracy at the checkpoint against the forecast and the outcome.

    Only exact forecasts of 1 and 0 are compared; the event bar is read from the
    panel configuration, whose hash must match the one recorded with each cohort.
    """
    config = json.loads((repository_root() / "configs" / "icl_panel.json").read_text())
    config["betas"] = tuple(config["betas"])
    config_hash = ICLConfig(**config).validate().hash()
    q1, q0, everyone = [], [], []
    hashes = set()
    checkpoints = set()
    for index in range(len(claim["artifacts"])):
        payload = load_json(root, _artifact(claim, index))
        hashes.add(payload["config_hash"])
        checkpoints.add(payload["checkpoint_step"])
        for state in payload["states"]:
            row = (state["metrics"]["icl_score"], state["outcome"])
            everyone.append(row[0])
            if state["q_hat"] == 1.0:
                q1.append(row)
            elif state["q_hat"] == 0.0:
                q0.append(row)
    top = max(score for score, _y in q1)
    above = sorted(score for score, y in q0 if y == 0 and score > top)
    return {
        "config_hash_matches": hashes == {config_hash},
        "event_bar": config["icl_acc_thresh"],
        "checkpoint_step": sorted(checkpoints),
        "n_parents": len(everyone),
        "forecast_1_parents": len(q1),
        "forecast_1_acquired": sum(y for _s, y in q1),
        "forecast_1_accuracy_range": [min(s for s, _y in q1), top],
        "forecast_0_parents": len(q0),
        "forecast_0_acquired": sum(y for _s, y in q0),
        "forecast_0_non_acquirers_above": len(above),
        "forecast_0_non_acquirers_above_range": [above[0], above[-1]],
        "highest_accuracy_at_checkpoint": max(everyone),
    }


def derive_modadd_lead_time(root: Path, claim: dict) -> dict:
    """Updates from the committor checkpoint to each acquirer's own event, 32 states."""
    rows = load_json(root, _artifact(claim, 0))["per_state"]
    states = rows["primary"] + rows["replication"]
    checkpoint = load_json(root, _artifact(claim, 1))["meta"]["ckpt"]
    step = int(checkpoint.removeprefix("ckpt_").removesuffix(".pt"))
    acquirers = [s for s in states if s["outcome"] == 1]
    events = sorted(s["grok_event_step"] for s in acquirers)
    leads = [event - step for event in events]
    forecasts = sorted(s["q_hat"] for s in acquirers)
    return {
        "n_states": len(states),
        "checkpoint_step": step,
        "n_acquirers": len(acquirers),
        "acquirer_initializations": len({s["seed"].split("_sib")[0] for s in acquirers}),
        "event_step_range": [events[0], events[-1]],
        "median_lead": median(leads),
        "lead_range": [leads[0], leads[-1]],
        "acquirers_with_forecast_1": sum(q == 1.0 for q in forecasts),
        "other_acquirer_forecasts": [q for q in forecasts if q != 1.0],
    }


register("frontier_polypythias_split", derive_polypythias_split)
register("frontier_icl_diversity_control", derive_icl_diversity_control)
register("frontier_modadd_field_gap", derive_modadd_field_gap)
register("frontier_commitment_time", derive_commitment_time)
register("frontier_icl_replication", derive_icl_replication)
register("icl_exact_tests", derive_icl_exact_tests)
register("visible_accuracy", derive_visible_accuracy)
register("modadd_lead_time", derive_modadd_lead_time)
