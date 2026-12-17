"""Cheap readout, dosing, alignment factorial, parity, allocation and Pythia 14M steering."""

from __future__ import annotations

import functools
import hashlib
import math
import random
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr, ttest_ind

from .derive import auc, brier, load_json, load_rows, register
from .derive_rerun import exact_percentile_bootstrap


def _artifact(claim: dict, index: int = 0) -> str:
    declared = claim["artifacts"][index]
    return declared.split(":", 1)[1] if ":" in declared else declared


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# cheap readout with branching on uncertain parents

CASCADE_SEED = 20260924
CASCADE_FRACTIONS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
CASCADE_REPORTED = (0.0, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0)
CASCADE_WIDTHS = (16, 8, 4, 2)
CASCADE_SUBSETS = 300
CASCADE_BOOTSTRAP = 10_000
CASCADE_NESTED_SEED = 20261106
CASCADE_NESTED_DRAWS = 300


def _pair_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    positive = scores[labels == 1]
    negative = scores[labels == 0]
    greater = (positive[:, None] > negative[None, :]).mean()
    equal = (positive[:, None] == negative[None, :]).mean()
    return float(greater + 0.5 * equal)


def _cascade_scores(readout: np.ndarray, order: np.ndarray, fraction: float, q: np.ndarray):
    branched = np.zeros(len(readout), bool)
    branched[order[: int(round(fraction * len(readout)))]] = True
    # branched parents are ordered by q between the readout's low and high tails
    return np.where(branched, 1 + q, np.where(readout > 0.5, 2 + readout, readout))


def _nested_auc(scores: dict, outcome: np.ndarray, index: np.ndarray) -> tuple[float, list[float]]:
    """AUC when each parent's cascade fraction is picked on the other parents."""
    picked, chosen = np.zeros(len(index)), []
    for held in range(len(index)):
        keep = np.arange(len(index)) != held
        by_fraction = {
            f: _pair_auc(scores[f][index][keep], outcome[index][keep]) for f in CASCADE_FRACTIONS
        }
        top = max(by_fraction.values())
        fraction = min(f for f in CASCADE_FRACTIONS if abs(by_fraction[f] - top) < 1e-12)
        picked[held] = scores[fraction][index][held]
        chosen.append(fraction)
    return _pair_auc(picked, outcome[index]), chosen


@functools.lru_cache(maxsize=4)
def _cascade(digest: str, path: str, counts_digest: str, counts_path: str) -> dict:
    payload = load_json(Path(path).parent, Path(path).name)
    parents = payload["parents"]
    readout = np.array([row["readout_probability"] for row in parents], float)
    outcome = np.array([row["own_outcome"] for row in parents], int)
    n = len(parents)
    # the restart estimates are the stored 16-branch counts of each parent
    counts = {r["parent"]: r for r in load_rows(Path(counts_path).parent, Path(counts_path).name)}
    if [int(counts[row["parent"]]["own_outcome"]) for row in parents] != outcome.tolist():
        raise ValueError("stored restart counts disagree with the panel outcomes")
    width = int(counts[parents[0]["parent"]]["reset_b"])
    branches = np.array(
        [
            [1] * int(counts[row["parent"]]["reset_k"])
            + [0] * (width - int(counts[row["parent"]]["reset_k"]))
            for row in parents
        ]
    )
    order = np.argsort(np.abs(readout - 0.5), kind="stable")
    rng = np.random.default_rng(CASCADE_SEED)  # draws in the original order
    curves = {}
    for width in CASCADE_WIDTHS:
        if width == branches.shape[1]:
            estimates = [branches.mean(1)]
        else:
            estimates = [
                np.array([rng.choice(branches[i], width, replace=False).mean() for i in range(n)])
                for _ in range(CASCADE_SUBSETS)
            ]
        curves[width] = [
            float(
                np.mean(
                    [
                        _pair_auc(_cascade_scores(readout, order, fraction, q), outcome)
                        for q in estimates
                    ]
                )
            )
            for fraction in CASCADE_FRACTIONS
        ]
    full = branches.mean(1)
    half = _cascade_scores(readout, order, 0.5, full)
    minus_full, minus_readout = [], []
    for _ in range(CASCADE_BOOTSTRAP):
        index = rng.integers(0, n, n)
        if outcome[index].min() == outcome[index].max():
            continue
        cascade_auc = _pair_auc(half[index], outcome[index])
        minus_full.append(cascade_auc - _pair_auc(full[index], outcome[index]))
        minus_readout.append(cascade_auc - _pair_auc(readout[index], outcome[index]))
    scores = {f: _cascade_scores(readout, order, f, full) for f in CASCADE_FRACTIONS}
    nested, chosen = _nested_auc(scores, outcome, np.arange(n))
    nested_rng = np.random.default_rng(CASCADE_NESTED_SEED)
    nested_minus_full = []
    for _ in range(CASCADE_NESTED_DRAWS):
        index = nested_rng.integers(0, n, n)
        if outcome[index].min() == outcome[index].max():
            continue
        value, _chosen = _nested_auc(scores, outcome, index)
        nested_minus_full.append(value - _pair_auc(full[index], outcome[index]))
    reported = [CASCADE_FRACTIONS.index(f) for f in CASCADE_REPORTED]
    return {
        "n_parents": n,
        "n_acquire": int(outcome.sum()),
        "branches_per_parent": int(branches.shape[1]),
        "readout_auc": auc(readout.tolist(), outcome.tolist()),
        "full_committor_auc": auc(full.tolist(), outcome.tolist()),
        "curve_width16": [curves[16][i] for i in reported],
        "curve_width8": [curves[8][i] for i in reported],
        "curve_width4": [curves[4][i] for i in reported],
        "curve_width2": [curves[2][i] for i in reported],
        "nested_auc": nested,
        "nested_folds_at_half": sum(f == 0.5 for f in chosen),
        "nested_minus_full": float(np.mean(nested_minus_full)),
        "nested_minus_full_ci95": [float(v) for v in np.percentile(nested_minus_full, [2.5, 97.5])],
        "half_branched_width16_auc": auc(half.tolist(), outcome.tolist()),
        "half_branched_minus_full": curves[16][5] - curves[16][10],
        "half_branched_minus_full_ci95": [float(v) for v in np.percentile(minus_full, [2.5, 97.5])],
        "half_branched_minus_readout": curves[16][5] - curves[16][0],
        "half_branched_minus_readout_ci95": [
            float(v) for v in np.percentile(minus_readout, [2.5, 97.5])
        ],
        "half_branched_width2_cost_fraction": 0.5 * 2 / branches.shape[1],
    }


def _standardized_logistic(features: np.ndarray, labels: np.ndarray, strength: float):
    mean = features.mean(0)
    scale = features.std(0)
    z = (features - mean) / scale

    def objective(theta: np.ndarray):
        weights, bias = theta[:-1], theta[-1]
        logits = z @ weights + bias
        loss = strength * np.sum(np.logaddexp(0.0, logits) - labels * logits)
        residual = strength * (1.0 / (1.0 + np.exp(-logits)) - labels)
        loss += 0.5 * weights @ weights
        return loss, np.concatenate([z.T @ residual + weights, [residual.sum()]])

    fit = minimize(
        objective,
        np.zeros(z.shape[1] + 1),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 10_000, "ftol": 1e-15, "gtol": 1e-12},
    )
    if not fit.success:
        raise ValueError(f"readout refit did not converge: {fit.message}")

    def predict(other: np.ndarray) -> np.ndarray:
        logits = ((other - mean) / scale) @ fit.x[:-1] + fit.x[-1]
        return 1.0 / (1.0 + np.exp(-logits))

    return predict


def derive_cascade_readout(root: Path, claim: dict) -> dict:
    """Cheap readout alone, the cascade curve, and the readout refit from features."""
    path = root / _artifact(claim, 0)
    counts = root / _artifact(claim, 2)
    result = dict(_cascade(_digest(path), str(path), _digest(counts), str(counts)))
    rows = load_rows(root, _artifact(claim, 1))
    names = [name for name in rows[0] if name.startswith("s1_")]
    training = [row for row in rows if row["split"] == "training"]
    panel = [row for row in rows if row["split"] == "panel"]
    payload = load_json(root, _artifact(claim, 0))
    if [row["parent"] for row in panel] != [row["parent"] for row in payload["parents"]]:
        raise ValueError("panel feature rows are not in panel order")
    x_train = np.array([[float(row[name]) for name in names] for row in training])
    y_train = np.array([int(row["own_outcome"]) for row in training])
    x_panel = np.array([[float(row[name]) for name in names] for row in panel])
    refit = _standardized_logistic(x_train, y_train, 1.0)(x_panel)
    stored = np.array([row["readout_probability"] for row in payload["parents"]])
    seeds = sorted(int(row["parent"].removeprefix("seed_")) for row in training)
    outcome = [row["own_outcome"] for row in payload["parents"]]
    result.update(
        {
            "training_parents": len(training),
            "training_acquire": int(y_train.sum()),
            "training_seed_first": seeds[0],
            "training_seed_last": seeds[-1],
            "training_disjoint_from_panel": not (
                {row["parent"] for row in training} & {row["parent"] for row in panel}
            ),
            "feature_count": len(names),
            "refit_readout_auc": auc(refit.tolist(), outcome),
            "refit_max_abs_difference_below_0p005": bool(np.abs(refit - stored).max() < 0.005),
        }
    )
    return result


# dose census: dose response and committor-guided dosing

DOSES = (0, 10, 25, 50, 75)
DOSING_RULE = {"q>=0.5": 0, "0<q<0.5": 10, "q=0": 75}
DOSING_SEED = 20260923
DOSING_SHUFFLES = 200_000
DOSING_BOOTSTRAP = 20_000


def _treated(row: dict, dose: int) -> int:
    return int(row["dose_zero_outcome"] if dose == 0 else row["treatment_outcomes"][str(dose)])


def _stratum_plan(rows: list[dict]) -> dict[str, int]:
    plan = {}
    for stratum in DOSING_RULE:
        members = [row for row in rows if row["q_stratum"] == stratum]
        rates = {dose: sum(_treated(row, dose) for row in members) / len(members) for dose in DOSES}
        best = max(rates.values())
        plan[stratum] = min(dose for dose, rate in rates.items() if rate >= best - 1e-12)
    return plan


@functools.lru_cache(maxsize=4)
def _dosing(digest: str, path: str) -> dict:
    rows = load_json(Path(path).parent, Path(path).name)["parent_rows"]
    n = len(rows)
    assigned = [DOSING_RULE[row["q_stratum"]] for row in rows]
    observed = sum(_treated(row, dose) for row, dose in zip(rows, assigned, strict=True))
    fixed = [sum(_treated(row, dose) for row in rows) for dose in DOSES]
    leave_one_out = [
        _stratum_plan(rows[:i] + rows[i + 1 :])[row["q_stratum"]] for i, row in enumerate(rows)
    ]
    counts = Counter(assigned)
    expected = Fraction(
        sum(_treated(row, dose) * counts[dose] for row in rows for dose in counts), n
    )
    rng = random.Random(DOSING_SEED)
    shuffled = []
    for _ in range(DOSING_SHUFFLES):
        permuted = assigned[:]
        rng.shuffle(permuted)
        shuffled.append(sum(_treated(row, dose) for row, dose in zip(rows, permuted, strict=True)))
    boot = []
    for _ in range(DOSING_BOOTSTRAP):
        index = [rng.randrange(n) for _ in range(n)]
        sample = [rows[i] for i in index]
        doses = [assigned[i] for i in index]
        sample_counts = Counter(doses)
        hit = sum(_treated(row, dose) for row, dose in zip(sample, doses, strict=True))
        mean = sum(_treated(row, d) * sample_counts[d] / n for row in sample for d in sample_counts)
        boot.append((hit - mean) / n)
    boot.sort()
    return {
        "n_parents": n,
        "strata_sizes": [counts[DOSING_RULE[s]] for s in ("q>=0.5", "0<q<0.5", "q=0")],
        "guided_acquisitions": observed,
        "guided_pulse_updates": sum(assigned),
        "fixed_dose_acquisitions": fixed,
        "best_fixed_dose_pulse_updates": max(DOSES) * n,
        "pulse_update_saving_vs_best_fixed": 1 - sum(assigned) / (max(DOSES) * n),
        "leave_one_out_plan_identical": leave_one_out == assigned,
        "leave_one_out_plan_is_rule": _stratum_plan(rows) == DOSING_RULE,
        "shuffled_expectation": float(expected),
        "shuffled_max": max(shuffled),
        "shuffles_reaching_guided": sum(value >= observed for value in shuffled),
        "difference_per_parent": float((observed - expected) / n),
        "difference_bootstrap_95": [
            boot[int(0.025 * len(boot))],
            boot[int(0.975 * len(boot))],
        ],
    }


def derive_committor_dosing(root: Path, claim: dict) -> dict:
    """Replay the stratum dosing rule on the recorded dose census."""
    path = root / _artifact(claim)
    return dict(_dosing(_digest(path), str(path)))


def derive_dose_response(root: Path, claim: dict) -> dict:
    """Treatment minus control by dose, exact intervals, and the dose-forecast association."""
    rows = load_json(root, _artifact(claim))["parent_rows"]
    result: dict = {
        "n_parents": len(rows),
        "dose_zero_acquisitions": sum(int(row["dose_zero_outcome"]) for row in rows),
    }
    differences, intervals, control_only = [], [], []
    for dose in DOSES[1:]:
        values = [
            Fraction(
                int(row["treatment_outcomes"][str(dose)]) - int(row["control_outcomes"][str(dose)])
            )
            for row in rows
        ]
        differences.append(float(sum(values) / len(values)))
        intervals.append(exact_percentile_bootstrap(values))
        control_only.append(sum(value < 0 for value in values))
    result["risk_differences"] = differences
    result["intervals_95"] = intervals
    result["control_only_pairs"] = control_only
    result["spearman_starting_q_vs_required_dose"] = float(
        spearmanr(
            [float(row["starting_q"]) for row in rows],
            [int(row["required_dose_rank_code"]) for row in rows],
        ).statistic
    )
    display = Counter(str(row["required_dose_display"]) for row in rows)
    result["required_dose_counts"] = [display[key] for key in ("0", "10", "25", "50", "75", ">75")]
    return result


# released Pythia 14M: restart screen and pulses


def _screen(rows: list[dict]) -> list[dict]:
    return [
        row for row in rows if row["arm"] == "control" and int(row["data_order_seed"]) < 20273000
    ]


def derive_steering_screen(root: Path, claim: dict) -> dict:
    """Restart screen over 17 released parents from the per-branch endpoint table."""
    rows = _screen(load_rows(root, _artifact(claim)))
    parents: dict[tuple[int, int], list[dict]] = {}
    for row in rows:
        parents.setdefault((int(row["parent_step"]), int(row["parent_seed"])), []).append(row)

    def events(key: tuple[int, int]) -> list[int]:
        return [sum(int(r["event_at_endpoint"]) for r in parents[key]), len(parents[key])]

    def endpoints(keys: list[tuple[int, int]]) -> list[float]:
        values = [float(r["endpoint_score_nats"]) for key in keys for r in parents[key]]
        return [min(values), max(values)]

    early = sorted(key for key in parents if key[0] == 512)
    late = sorted(key for key in parents if key[0] == 1000)
    late_converting = [key for key in late if events(key)[0] == events(key)[1]]
    late_open = [key for key in late if events(key)[0] == 0]
    return {
        "n_parents": len(parents),
        "n_branches": len(rows),
        "step512_branches": sum(len(parents[key]) for key in early),
        "step1000_branches": sum(len(parents[key]) for key in late),
        "step512_seeds_all_zero": [key[1] for key in early if events(key)[0] == 0],
        "step512_endpoint_range": endpoints(early),
        "step1000_seeds_all_converting": [key[1] for key in late_converting],
        "step1000_converting_endpoint_range": endpoints(late_converting),
        "step1000_seeds_zero": [key[1] for key in late_open],
        "step1000_zero_endpoint_range": endpoints(late_open),
        "branches_per_parent": sorted({len(value) for value in parents.values()}),
    }


def _arm(payload: dict, name: str) -> dict:
    arm = payload["arms"][name]
    values = [float(v) for v in arm["endpoint_values"]]
    secondary = {key: [float(v) for v in vals] for key, vals in arm["secondary_values"].items()}
    return {
        "n": len(values),
        "acquired": sum(v <= float(payload["threshold_nats"]) for v in values),
        "values": values,
        "mean": float(np.mean(values)),
        "secondary": {key: float(np.mean(vals)) for key, vals in secondary.items()},
        "training_loss": float(arm["training_loss_endpoint_mean"]),
    }


def derive_steering_dose(root: Path, claim: dict) -> dict:
    """One pulse dose on the seed-4 step-1,000 parent against its matched control and restarts."""
    payload = load_json(root, _artifact(claim))
    dose = claim["dose"]
    pulse = _arm(payload, f"pulse_{dose}")
    control = _arm(payload, f"sham_{dose}")
    restarts = _arm(payload, "control_fresh")
    welch = ttest_ind(pulse["values"], control["values"], equal_var=False)
    natural = "natural_half48_seed1732"
    result = {
        "pulse_acquired": [pulse["acquired"], pulse["n"]],
        "matched_control_acquired": [control["acquired"], control["n"]],
        "restarts_acquired": [restarts["acquired"], restarts["n"]],
        "pulse_endpoint_mean": pulse["mean"],
        "pulse_endpoint_range": [min(pulse["values"]), max(pulse["values"])],
        "matched_control_endpoint_mean": control["mean"],
        "restarts_endpoint_mean": restarts["mean"],
        "pulse_minus_matched_control": pulse["mean"] - control["mean"],
        "welch_p": float(welch.pvalue),
        "ranges_disjoint": max(pulse["values"]) < min(control["values"])
        or min(pulse["values"]) > max(control["values"]),
        "pulse_natural_text_readout": pulse["secondary"][natural],
        "matched_control_natural_text_readout": control["secondary"][natural],
        "secondary_differences": [
            pulse["secondary"][key] - control["secondary"][key]
            for key in ("random_half24_seed1730", "random_half96_seed1731", natural)
        ],
        "pulse_training_loss": pulse["training_loss"],
        "matched_control_training_loss": control["training_loss"],
    }
    lower, upper = claim.get("bar_free_interval", [None, None])
    if lower is not None:
        result["bar_free_separation"] = (
            max(pulse["values"]) < upper
            and min(control["values"]) > lower
            and min(restarts["values"]) > lower
        )
    if len(claim["artifacts"]) > 1:
        rows = load_rows(root, _artifact(claim, 1))
        stage = [
            row
            for row in rows
            if int(row["parent_step"]) == 512
            and (row["arm"] != "control" or int(row["data_order_seed"]) >= 20273000)
        ]
        arms: dict[tuple[str, str], list[float]] = {}
        for row in stage:
            key = (row["parent_seed"], row["arm"])
            arms.setdefault(key, []).append(float(row["endpoint_score_nats"]))
        means = [float(np.mean(values)) for values in arms.values()]
        result["step512_stage2_acquired"] = [
            sum(int(row["event_at_endpoint"]) for row in stage),
            len(stage),
        ]
        result["step512_stage2_arm_mean_range"] = [min(means), max(means)]
    return result


# allocation on the regenerated 72-parent panel, fresh cohort, intermediate forecasts

PREFIX_STUDY = "committor-prefix-targeting-20260917-v1"
PREFIX_SLOTS = 57


def _tie(parent: str) -> str:
    return hashlib.sha256(f"{PREFIX_STUDY}|tie|{parent}".encode()).hexdigest()


def derive_prefix_allocation(root: Path, claim: dict) -> dict:
    """Committor targeting at step 100 against waiting until step 2,600, per parent."""
    rows = load_json(root, _artifact(claim))["per_parent"]
    parents = list(rows)
    n = len(parents)
    committor = set(sorted(parents, key=lambda p: (rows[p]["q_hat"], _tie(p)))[:PREFIX_SLOTS])
    uncrossed = sorted((p for p in parents if not rows[p]["crossed_by_prefix"]), key=_tie)
    crossed = sorted((p for p in parents if rows[p]["crossed_by_prefix"]), key=_tie)
    waiting = set((uncrossed + crossed)[:PREFIX_SLOTS])

    def policy(selected: set[str], arm: str) -> list[int]:
        return [rows[p][arm] if p in selected else rows[p]["C"] for p in parents]

    guided = policy(committor, "T100")
    wait = policy(waiting, "T2600")
    untreated = sum(rows[p]["C"] for p in parents)
    random_expectation = untreated + Fraction(PREFIX_SLOTS, n) * sum(
        rows[p]["T100"] - rows[p]["C"] for p in parents
    )
    differences = np.array([a - b for a, b in zip(guided, wait, strict=True)], float)
    rng = np.random.default_rng(0)
    boots = [rng.choice(differences, n, replace=True).mean() for _ in range(20_000)]
    return {
        "n_parents": n,
        "guided_acquisitions": sum(guided),
        "random_expectation": float(random_expectation),
        "forecast_auc_vs_own": auc(
            [rows[p]["q_hat"] for p in parents], [rows[p]["C"] for p in parents]
        ),
        "untreated_acquisitions": untreated,
        "treat_all_step100": sum(rows[p]["T100"] for p in parents),
        "treat_all_step2600": sum(rows[p]["T2600"] for p in parents),
        "wait_acquisitions": sum(wait),
        "committor_set_at_step2600": sum(policy(committor, "T2600")),
        "wait_set_at_step100": sum(policy(waiting, "T100")),
        "acquired_by_step2600": len(crossed),
        "guided_minus_wait": float(differences.mean()),
        "guided_minus_wait_ci95": [float(v) for v in np.percentile(boots, [2.5, 97.5])],
        "parents_favouring_wait": int((differences < 0).sum()),
        "parents_favouring_guided": int((differences > 0).sum()),
    }


def _pulse_probability(score: np.ndarray, slots: int) -> np.ndarray:
    """Lowest `slots` scores with boundary ties in uniform random order, averaged exactly."""
    lower = (score[None, :] < score[:, None]).sum(1)
    tied = (score[None, :] == score[:, None]).sum(1)
    return np.clip((slots - lower) / tied, 0.0, 1.0)


def _subsampled_pulse_probability(k: np.ndarray, width: int, total: int, slots: int) -> np.ndarray:
    """Exact pulse probability when each forecast is j/width, j hypergeometric from k of total."""
    n = len(k)
    law = [
        [
            math.comb(int(ki), j) * math.comb(total - int(ki), width - j) / math.comb(total, width)
            for j in range(width + 1)
        ]
        for ki in k
    ]
    lower_count = np.arange(n)[:, None]
    tied_count = np.arange(n)[None, :]
    pulsed = np.zeros(n)
    for i in range(n):
        for j, p_value in enumerate(law[i]):
            if p_value == 0:
                continue
            # joint law of (others strictly lower, others tied) at score j/width
            joint = np.zeros((n, n))
            joint[0, 0] = 1.0
            for other in range(n):
                if other == i:
                    continue
                below = sum(law[other][:j])
                equal = law[other][j]
                step = joint * (1.0 - below - equal)
                step[1:, :] += joint[:-1, :] * below
                step[:, 1:] += joint[:, :-1] * equal
                joint = step
            share = np.clip((slots - lower_count) / (tied_count + 1), 0.0, 1.0)
            pulsed[i] += p_value * float((joint * share).sum())
    return pulsed


def derive_cost_replay(root: Path, claim: dict) -> dict:
    """The 57-slot allocation with forecasts from fewer branches or from the readout alone."""
    rows = load_json(root, _artifact(claim, 0))["per_parent"]
    readout = {r["parent"]: r for r in load_json(root, _artifact(claim, 1))["parents"]}
    parents = list(rows)
    k = np.array([rows[p]["k"] for p in parents])
    untreated = np.array([rows[p]["C"] for p in parents], float)
    treated = np.array([rows[p]["T100"] for p in parents], float)
    readout_q = np.array([readout[p]["readout_probability"] for p in parents])
    total = len(readout[parents[0]]["reset_branch_outcomes"])
    n = len(parents)

    def acquisitions(pulsed: np.ndarray) -> float:
        return float(untreated.sum() + (pulsed * (treated - untreated)).sum())

    full = _pulse_probability(k / total, PREFIX_SLOTS)
    one = acquisitions(_subsampled_pulse_probability(k, 1, total, PREFIX_SLOTS))
    random_allocation = float(untreated.sum() + PREFIX_SLOTS / n * (treated - untreated).sum())
    one_branch_updates = n * claim["branch_updates"]
    return {
        "n_parents": n,
        "records_agree": all(
            sum(readout[p]["reset_branch_outcomes"]) == rows[p]["k"]
            and readout[p]["own_outcome"] == rows[p]["C"]
            for p in parents
        ),
        "full_forecast": acquisitions(full),
        "two_branches": acquisitions(_subsampled_pulse_probability(k, 2, total, PREFIX_SLOTS)),
        "one_branch": one,
        "readout_alone": acquisitions(_pulse_probability(readout_q, PREFIX_SLOTS)),
        # a uniformly permuted forecast gives every parent the mean pulse probability
        "permuted_forecast": acquisitions(np.full(n, full.mean())),
        "random_allocation": random_allocation,
        "one_branch_minus_random": one - random_allocation,
        "full_forecast_updates": n * total * claim["branch_updates"],
        "one_branch_updates": one_branch_updates,
        "one_branch_updates_over_saved_pulse_updates": one_branch_updates
        / ((n - PREFIX_SLOTS) * claim["pulse_updates"]),
    }


def derive_fresh_cohort(root: Path, claim: dict) -> dict:
    """Pulse against ordinary training and the random change of the same size, per parent."""
    rows = load_json(root, _artifact(claim))["parent_rows"]
    arms = ("diversity_k10_w50", "baseline_w50", "sham_normdir_w50")
    counts = [sum(int(row["outcomes"][arm]) for row in rows) for arm in arms]

    def contrast(first: str, second: str) -> dict:
        values = [
            Fraction(int(row["outcomes"][first]) - int(row["outcomes"][second])) for row in rows
        ]
        untied = sum(value != 0 for value in values)
        positive = sum(value > 0 for value in values)
        sign = Fraction(sum(math.comb(untied, k) for k in range(positive, untied + 1)), 2**untied)
        return {
            "point": float(sum(values) / len(values)),
            "interval": exact_percentile_bootstrap(values),
            "signs": [positive, sum(value < 0 for value in values), len(values) - untied],
            "sign_p": float(sign),
        }

    control = contrast(arms[0], arms[1])
    matched = contrast(arms[0], arms[2])
    return {
        "n_parents": len(rows),
        "arm_acquisitions": counts,
        "treatment_minus_control": control["point"],
        "treatment_minus_control_ci95": control["interval"],
        "treatment_minus_control_signs": control["signs"],
        "treatment_minus_control_sign_p": control["sign_p"],
        "attainable_minimum_sign_p": 2.0 ** -len(rows),
        "treatment_minus_random_change": matched["point"],
        "treatment_minus_random_change_ci95": matched["interval"],
        "treatment_minus_random_change_signs": matched["signs"],
    }


def derive_intermediate_forecasts(root: Path, claim: dict) -> dict:
    """Ranking and Brier score among held-out forecasts strictly between zero and one."""
    rows = load_rows(root, _artifact(claim))
    q = [float(row["forecast_q"]) for row in rows]
    y = [int(row["outcome"]) for row in rows]
    middle = [(a, b) for a, b in zip(q, y, strict=True) if 0.0 < a < 1.0]
    zeros = [b for a, b in zip(q, y, strict=True) if a == 0.0]
    ones = [b for a, b in zip(q, y, strict=True) if a == 1.0]
    return {
        "n_intermediate": len(middle),
        "positives": sum(b for _, b in middle),
        "auc": auc([a for a, _ in middle], [b for _, b in middle]),
        "brier": brier([a for a, _ in middle], [b for _, b in middle]),
        "zero_forecasts": [len(zeros), sum(zeros)],
        "one_forecasts": [len(ones), sum(ones)],
    }


register("cascade_readout", derive_cascade_readout)
register("committor_dosing", derive_committor_dosing)
register("dose_response", derive_dose_response)
register("steering_screen", derive_steering_screen)
register("steering_dose", derive_steering_dose)
register("prefix_allocation", derive_prefix_allocation)
register("cost_replay", derive_cost_replay)
register("fresh_cohort", derive_fresh_cohort)
register("intermediate_forecasts", derive_intermediate_forecasts)


# alignment versus displacement, sparse parity, and the 16-parent replication


def _exact_contrast(values: list[Fraction]) -> dict:
    return {
        "point": float(sum(values) / len(values)),
        "interval_95": exact_percentile_bootstrap(values),
        "signs": [
            sum(v > 0 for v in values),
            sum(v < 0 for v in values),
            sum(v == 0 for v in values),
        ],
    }


def derive_factorial(root: Path, claim: dict) -> dict:
    """Novelty by alignment factorial on 42 parents (main evaluation bank)."""
    rows = load_rows(root, _artifact(claim, 0))
    rates = load_json(root, _artifact(claim, 1))
    n = len(rows)

    def cell(row: dict, name: str) -> list[int]:
        return [int(row[f"{name}_r{i}"]) for i in range(4)]

    # interaction = (NC - mean ND) - (FC - mean FD), per parent
    novelty = [
        Fraction(int(r["novel_coherent"])) - Fraction(sum(cell(r, "novel_deranged")), 4)
        for r in rows
    ]
    interaction = [
        v - (Fraction(int(r["familiar_coherent"])) - Fraction(sum(cell(r, "familiar_deranged")), 4))
        for v, r in zip(novelty, rows, strict=True)
    ]
    counts = {name: round(rate * rates["n_parents"]) for name, rate in rates["arm_rates"].items()}
    novel = _exact_contrast(novelty)
    both = _exact_contrast(interaction)
    return {
        "n_parents": n,
        "aligned_pulse": sum(int(r["novel_coherent"]) for r in rows),
        "familiar_replay": sum(int(r["familiar_coherent"]) for r in rows),
        "novel_shuffle": sum(int(r["novel_deranged_r0"]) for r in rows),
        "ordinary_training": counts["ordinary_training"],
        "random_change_same_size": counts["random_change_same_size"],
        "recorded_counts_match_parents": counts["aligned_pulse"]
        == sum(int(r["novel_coherent"]) for r in rows)
        and counts["familiar_replay"] == sum(int(r["familiar_coherent"]) for r in rows)
        and counts["novel_shuffle"] == sum(int(r["novel_deranged_r0"]) for r in rows),
        "aligned_minus_novel_shuffle": novel["point"],
        "aligned_minus_novel_shuffle_ci95": novel["interval_95"],
        "aligned_minus_novel_shuffle_signs": novel["signs"],
        "interaction": both["point"],
        "interaction_ci95": both["interval_95"],
        "interaction_signs": both["signs"],
    }


def derive_parity_matched_control(root: Path, claim: dict) -> dict:
    """Sparse parity: treatment against the matched control on the same inputs, per parent."""
    rows = load_rows(root, _artifact(claim))
    effects = [
        Fraction(
            int(r["treatment_acquisitions"]) - int(r["matched_control_acquisitions"]),
            int(r["branches"]),
        )
        for r in rows
    ]
    contrast = _exact_contrast(effects)
    positive = contrast["signs"][0]
    return {
        "n_parents": len(rows),
        "treatment": [
            sum(int(r["treatment_acquisitions"]) for r in rows),
            sum(int(r["branches"]) for r in rows),
        ],
        "matched_control": [
            sum(int(r["matched_control_acquisitions"]) for r in rows),
            sum(int(r["branches"]) for r in rows),
        ],
        "control": [
            sum(int(r["control_acquisitions"]) for r in rows),
            sum(int(r["branches"]) for r in rows),
        ],
        "effects": [float(v) for v in effects],
        "mean_effect": contrast["point"],
        "mean_effect_ci95": contrast["interval_95"],
        "positive_parents": positive,
        "sign_p": float(Fraction(1, 2**positive)) if positive == len(rows) else None,
    }


def derive_replication(root: Path, claim: dict) -> dict:
    """Fresh 16-parent replication: treatment minus ordinary training."""
    rows = load_rows(root, _artifact(claim))
    diffs = [Fraction(int(r["treatment_outcome"]) - int(r["control_outcome"])) for r in rows]
    contrast = _exact_contrast(diffs)
    return {
        "n_parents": len(rows),
        "treatment_acquisitions": sum(int(r["treatment_outcome"]) for r in rows),
        "control_acquisitions": sum(int(r["control_outcome"]) for r in rows),
        "risk_difference": contrast["point"],
        "risk_difference_ci95": contrast["interval_95"],
        "treatment_only_control_only_concordant": contrast["signs"],
    }


register("factorial", derive_factorial)
register("parity_matched_control", derive_parity_matched_control)
register("replication", derive_replication)
