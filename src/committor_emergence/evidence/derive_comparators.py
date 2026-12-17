"""Comparators, decision-time cost, fitted TD and carry calibration from per-parent scores."""

from __future__ import annotations

import functools
import hashlib
import itertools
import math
from pathlib import Path

import numpy as np

from .derive import convolve_counts, doubled_u, exact_u_counts, load_json, load_rows, register

BOOT_DRAWS = 20_000
PANEL_SEED = 20260716
TD_SEED = 20260812
CARRY_SEED = 20260812
CARRY_DRAWS = 100_000


def _artifact(claim: dict, index: int = 0) -> str:
    declared = claim["artifacts"][index]
    return declared.split(":", 1)[1] if ":" in declared else declared


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _number(text: str) -> float:
    return float(text) if text not in ("", "nan") else math.nan


def _auc(scores: np.ndarray, labels: np.ndarray) -> float:
    positive = scores[labels == 1]
    negative = scores[labels == 0]
    if len(positive) == 0 or len(negative) == 0:
        return math.nan
    greater = (positive[:, None] > negative[None, :]).sum()
    equal = (positive[:, None] == negative[None, :]).sum()
    return float((greater + 0.5 * equal) / (len(positive) * len(negative)))


def _brier(scores: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean((scores - labels) ** 2))


def _interval(values) -> list[float]:
    values = np.asarray(values, float)
    return [
        float(np.percentile(values, 2.5, method="linear")),
        float(np.percentile(values, 97.5, method="linear")),
    ]


def _cluster_draws(clusters: list[str], seed: int, *, ordered: bool = False) -> list[np.ndarray]:
    """Whole-cluster resamples; clusters in first-seen order unless `ordered`."""
    blocks: dict[str, list[int]] = {}
    for index, cluster in enumerate(clusters):
        blocks.setdefault(cluster, []).append(index)
    keys = sorted(blocks) if ordered else list(blocks)
    members = [np.asarray(blocks[key], int) for key in keys]
    rng = np.random.default_rng(seed)
    return [
        np.concatenate([members[int(pick)] for pick in rng.integers(0, len(members), len(members))])
        for _ in range(BOOT_DRAWS)
    ]


def _paired(labels, comparator, proxy, committor, draws) -> dict:
    """Comparator AUC and Brier with the paired committor gap; degenerate draws are skipped."""
    comp_auc, comp_brier, gaps = [], [], []
    for index in draws:
        y = labels[index]
        if y.sum() in (0, len(y)):
            continue
        score_auc = _auc(comparator[index], y)
        comp_auc.append(score_auc)
        comp_brier.append(_brier(proxy[index], y))
        gaps.append(_auc(committor[index], y) - score_auc)
    point = _auc(comparator, labels)
    return {
        "auc": point,
        "auc_ci95": _interval(comp_auc),
        "brier": _brier(proxy, labels),
        "brier_ci95": _interval(comp_brier),
        "gap": [_auc(committor, labels) - point, *_interval(gaps)],
    }


# checkpoint-local comparators on the 93-parent panel

PANEL_METHODS = (
    "attention_entropy",
    "commutator_defect",
    "fourier_gini",
    "ildr",
    "spectral_entropy",
)
ICL_SYSTEMS = {"icl_full", "icl_panel", "icl_repl"}


@functools.lru_cache(maxsize=4)
def _panel(digest: str, path: str) -> dict:
    rows = load_rows(Path(path).parent, Path(path).name)
    labels = np.asarray([int(r["outcome"]) for r in rows])
    committor = np.asarray([float(r["committor"]) for r in rows])
    systems = [r["system"] for r in rows]

    def summary(method: str, keep=lambda i: True) -> dict:
        raw = np.asarray([_number(r[f"{method}_raw"]) for r in rows])
        proxy = np.asarray([_number(r[f"{method}_proxy"]) for r in rows])
        index = [i for i in range(len(rows)) if math.isfinite(raw[i]) and keep(i)]
        draws = _cluster_draws([rows[i]["cluster_id"] for i in index], PANEL_SEED)
        return _paired(labels[index], raw[index], proxy[index], committor[index], draws)

    out = {method: summary(method) for method in PANEL_METHODS}
    out["ildr_modular_s5"] = summary("ildr", lambda i: systems[i] in {"modadd", "s5_permcomp"})
    out["attention_entropy_icl"] = summary("attention_entropy", lambda i: systems[i] in ICL_SYSTEMS)
    for method in ("attention_entropy", "commutator_defect", "spectral_entropy"):
        out[f"{method}_modular"] = summary(method, lambda i: systems[i] == "modadd")

    draws = _cluster_draws([r["cluster_id"] for r in rows], PANEL_SEED)
    for name, column in (("lcpfn", "lcpfn"), ("lcpfn_exact_bin", "lcpfn_exact_bin")):
        scores = np.asarray([float(r[column]) for r in rows])
        out[name] = _paired(labels, scores, scores, committor, draws)
    exact = np.asarray([float(r["lcpfn_exact_bin"]) for r in rows])
    out["lcpfn_exact_bin_by_system"] = [
        _auc(
            exact[[i for i, s in enumerate(systems) if s == system]],
            labels[[i for i, s in enumerate(systems) if s == system]],
        )
        for system in sorted(set(systems))
    ]
    out["systems"] = sorted(set(systems))
    loss = np.asarray([float(r["precheckpoint_loss_loo"]) for r in rows])
    crossed = np.asarray([int(r["crossed_by_trace_0p75"]) for r in rows])
    out["precheckpoint_loss_auc"] = _auc(loss, labels)
    out["crossed_auc"] = _auc(crossed.astype(float), labels)
    out["crossed_positives"] = [int(crossed[labels == 1].sum()), int((labels == 1).sum())]
    out["crossed_negatives"] = [int(crossed[labels == 0].sum()), int((labels == 0).sum())]
    out["n_parents"] = len(rows)
    out["n_clusters"] = len({r["cluster_id"] for r in rows})
    out["committor_auc"] = _auc(committor, labels)
    return out


def _panel_for(root: Path, claim: dict, index: int = 0) -> dict:
    path = root / _artifact(claim, index)
    return _panel(_digest(path), str(path))


@functools.lru_cache(maxsize=4)
def _variants(digest: str, path: str) -> dict:
    rows = load_rows(Path(path).parent, Path(path).name)
    out = {}
    for method in dict.fromkeys(r["method"] for r in rows):
        part = [r for r in rows if r["method"] == method]
        draws = _cluster_draws([r["cluster_id"] for r in part], PANEL_SEED)
        labels = np.asarray([int(r["outcome"]) for r in part])
        out[method] = _paired(
            labels,
            np.asarray([float(r["raw"]) for r in part]),
            np.asarray([float(r["proxy"]) for r in part]),
            np.asarray([float(r["committor"]) for r in part]),
            draws,
        )
        out[method]["n"] = len(part)
    return out


@functools.lru_cache(maxsize=4)
def _prior_curves(digest: str, path: str) -> dict:
    rows = load_rows(Path(path).parent, Path(path).name)
    labels = np.asarray([int(r["outcome"]) for r in rows])
    scores = np.asarray([float(r["lcpfn_1000_draw_score"]) for r in rows])
    draws = _cluster_draws([r["curve_id"] for r in rows], PANEL_SEED)
    values = [_auc(scores[i], labels[i]) for i in draws if 0 < labels[i].sum() < len(i)]
    return {"n": len(rows), "auc": _auc(scores, labels), "auc_ci95": _interval(values)}


def derive_panel_comparators(root: Path, claim: dict) -> dict:
    """Checkpoint-local comparators and their paired gaps to the committor (Tables 1 and 5)."""
    panel = _panel_for(root, claim, 0)
    variants = _variants(_digest(root / _artifact(claim, 1)), str(root / _artifact(claim, 1)))
    fourier = derive_fourier(root, {"artifacts": [claim["artifacts"][2]]})
    attention = panel["attention_entropy"]
    gaps = {
        "attention_entropy": attention["gap"],
        "source_threshold_spectral_entropy": variants["spectral_entropy_source"]["gap"],
        "source_code_ildr": variants["ildr_source"]["gap"],
        "restricted_loss": variants["restricted_loss"]["gap"],
        "commutator_defect": panel["commutator_defect"]["gap"],
        "excluded_loss": variants["excluded_loss"]["gap"],
        "fourier_gini": panel["fourier_gini"]["gap"],
        "initialization_relative_ildr": panel["ildr"]["gap"],
        "initialization_relative_ildr_modular_s5": panel["ildr_modular_s5"]["gap"],
        "initialization_relative_spectral_entropy": panel["spectral_entropy"]["gap"],
        "attention_entropy_icl": panel["attention_entropy_icl"]["gap"],
        "attention_entropy_modular": panel["attention_entropy_modular"]["gap"],
        "commutator_defect_modular": panel["commutator_defect_modular"]["gap"],
        "spectral_entropy_modular": panel["spectral_entropy_modular"]["gap"],
    }
    # every paired comparison in Tables 1 and 5: these rows, LC-PFN and the Fourier read sites
    paired = [*gaps.values(), panel["lcpfn"]["gap"], fourier["fourier_minus_committor_auc"]]
    paired[-1] = [0.0 - paired[-1][0], 0.0 - paired[-1][2], 0.0 - paired[-1][1]]
    paired += [value for key, value in fourier.items() if key.startswith("gap_")]
    return {
        "n_parents": panel["n_parents"],
        "n_clusters": panel["n_clusters"],
        "committor_auc": panel["committor_auc"],
        "attention_entropy_auc": attention["auc"],
        "attention_entropy_auc_ci95": attention["auc_ci95"],
        "attention_entropy_brier_proxy": attention["brier"],
        "attention_entropy_brier_proxy_ci95": attention["brier_ci95"],
        **{f"gap_{name}": values for name, values in gaps.items()},
        "paired_comparisons": len(paired),
        "comparisons_favoring_committor": sum(values[0] > 0 for values in paired),
        "intervals_excluding_zero": sum(values[1] > 0 for values in paired),
    }


def derive_lcpfn(root: Path, claim: dict) -> dict:
    """LC-PFN on the panel, per system, and on curves from its own prior."""
    panel = _panel_for(root, claim, 0)
    prior_path = root / _artifact(claim, 1)
    prior = _prior_curves(_digest(prior_path), str(prior_path))
    return {
        "lcpfn_auc": panel["lcpfn"]["auc"],
        "lcpfn_auc_ci95": panel["lcpfn"]["auc_ci95"],
        "lcpfn_brier": panel["lcpfn"]["brier"],
        "committor_minus_lcpfn": panel["lcpfn"]["gap"],
        "exact_bin_auc": panel["lcpfn_exact_bin"]["auc"],
        "exact_bin_auc_ci95": panel["lcpfn_exact_bin"]["auc_ci95"],
        "systems": panel["systems"],
        "exact_bin_auc_by_system": panel["lcpfn_exact_bin_by_system"],
        "prior_curves": prior["n"],
        "prior_auc": prior["auc"],
        "prior_auc_ci95": prior["auc_ci95"],
    }


# Fourier synchronization, 21 eligible parents; draws are shared across read sites

FOURIER_SITES = (
    "primary_score",
    "source_sync_indicator",
    "pre_nonlinearity_score",
    "mlp_output_score",
    "attention_output_score",
    "all_pairs_score",
    "training_pairs_score",
    "modular_top2_s5_k1_score",
)


@functools.lru_cache(maxsize=4)
def _fourier(digest: str, path: str) -> dict:
    rows = load_rows(Path(path).parent, Path(path).name)
    labels = np.asarray([int(r["outcome"]) for r in rows])
    q = np.asarray([float(r["committor"]) for r in rows])
    draws = _cluster_draws([r["cluster_id"] for r in rows], PANEL_SEED, ordered=True)
    q_auc = [_auc(q[i], labels[i]) for i in draws]
    q_brier = [_brier(q[i], labels[i]) for i in draws]
    out = {
        "n_parents": len(rows),
        "n_clusters": len({r["cluster_id"] for r in rows}),
        "committor_auc": _auc(q, labels),
        "committor_brier": _brier(q, labels),
    }
    for site in FOURIER_SITES:
        scores = np.asarray([float(r[site]) for r in rows])
        site_auc, site_brier, diff_auc, diff_brier = [], [], [], []
        for index, qa, qb in zip(draws, q_auc, q_brier, strict=True):
            value = _auc(scores[index], labels[index])
            brier = _brier(scores[index], labels[index])
            if not math.isnan(value):
                site_auc.append(value)
                if not math.isnan(qa):
                    diff_auc.append(value - qa)
            site_brier.append(brier)
            diff_brier.append(brier - qb)
        point_auc = _auc(scores, labels)
        point_brier = _brier(scores, labels)
        out[site] = {
            "auc": point_auc,
            "auc_ci95": _interval(site_auc),
            "brier": point_brier,
            "brier_ci95": _interval(site_brier),
            "auc_minus_committor": [point_auc - out["committor_auc"], *_interval(diff_auc)],
            "brier_minus_committor": [point_brier - out["committor_brier"], *_interval(diff_brier)],
        }
    return out


def derive_fourier(root: Path, claim: dict) -> dict:
    """Fourier synchronization against the committor on the 21 parents where it is defined."""
    path = root / _artifact(claim)
    result = _fourier(_digest(path), str(path))
    primary = result["primary_score"]
    audit = (
        "all_pairs_score",
        "attention_output_score",
        "mlp_output_score",
        "modular_top2_s5_k1_score",
        "pre_nonlinearity_score",
        "source_sync_indicator",
        "training_pairs_score",
    )
    brier_gaps = [result[site]["brier_minus_committor"] for site in audit]

    def committor_minus(site: str) -> list[float]:
        point, low, high = result[site]["auc_minus_committor"]
        return [0.0 - point, 0.0 - high, 0.0 - low]

    return {
        "n_parents": result["n_parents"],
        "n_clusters": result["n_clusters"],
        "committor_auc": result["committor_auc"],
        "committor_brier": result["committor_brier"],
        "fourier_auc": primary["auc"],
        "fourier_auc_ci95": primary["auc_ci95"],
        "fourier_brier": primary["brier"],
        "fourier_brier_ci95": primary["brier_ci95"],
        "fourier_minus_committor_auc": primary["auc_minus_committor"],
        "fourier_minus_committor_brier": primary["brier_minus_committor"],
        "mlp_output_auc": result["mlp_output_score"]["auc"],
        "mlp_output_auc_ci95": result["mlp_output_score"]["auc_ci95"],
        "mlp_output_brier": result["mlp_output_score"]["brier"],
        "mlp_output_brier_ci95": result["mlp_output_score"]["brier_ci95"],
        **{f"gap_{site.removesuffix('_score')}": committor_minus(site) for site in audit},
        "audit_brier_gap_range": [
            min(gap[0] for gap in brier_gaps),
            max(gap[0] for gap in brier_gaps),
        ],
        "audit_brier_intervals_exclude_zero": all(gap[1] > 0 for gap in brier_gaps),
    }


# restart and direct continuation at equal decision times


def _weighted_auc(scores: np.ndarray, labels: np.ndarray, weights: np.ndarray) -> np.ndarray:
    positive = labels == 1
    negative = labels == 0
    credit = (scores[positive][:, None] > scores[negative][None, :]) + 0.5 * (
        scores[positive][:, None] == scores[negative][None, :]
    )
    wp = weights[:, positive]
    wn = weights[:, negative]
    return np.einsum("dp,pn,dn->d", wp, credit, wn) / (wp.sum(1) * wn.sum(1))


def _weighted_brier(scores: np.ndarray, labels: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return (weights * (scores - labels) ** 2).sum(1) / weights.sum(1)


@functools.lru_cache(maxsize=4)
def _decision_time(digest: str, path: str) -> dict:
    rows = load_rows(Path(path).parent, Path(path).name)
    taus = list(dict.fromkeys(r["tau"] for r in rows))
    first = [r for r in rows if r["tau"] == taus[0]]
    labels = np.asarray([int(r["outcome"]) for r in first])
    clusters = [r["cluster_id"] for r in first]
    blocks: dict[str, list[int]] = {}
    for index, cluster in enumerate(clusters):
        blocks.setdefault(cluster, []).append(index)
    members = list(blocks.values())
    rng = np.random.default_rng(PANEL_SEED)
    weights = np.zeros((BOOT_DRAWS, len(clusters)))
    for draw in range(BOOT_DRAWS):
        for pick in rng.integers(0, len(members), size=len(members)):
            weights[draw, members[int(pick)]] += 1.0
    out = {"taus": [float(t) for t in taus], "restart": [], "direct": [], "gap": []}
    identity = 0.0
    for tau in taus:
        part = [r for r in rows if r["tau"] == tau]
        assert [r["parent_id"] for r in part] == [r["parent_id"] for r in first]
        restart = np.asarray([float(r["restart_16"]) for r in part])
        parallel = np.asarray([float(r["parallel_16"]) for r in part])
        direct = np.asarray([float(r["direct"]) for r in part])
        identity = max(identity, float(np.max(np.abs(restart - parallel))))
        out["restart"].append([_auc(restart, labels), _brier(restart, labels)])
        out["direct"].append([_auc(direct, labels), _brier(direct, labels)])
        gap = _weighted_auc(restart, labels, weights) - _weighted_auc(direct, labels, weights)
        out["gap"].append([_auc(restart, labels) - _auc(direct, labels), *_interval(gap)])
    base = np.full(len(labels), labels.mean())
    out["base_rate"] = [_auc(base, labels), _brier(base, labels)]
    out["identity"] = identity
    out["n_parents"] = len(labels)
    out["n_clusters"] = len(members)
    return out


def derive_decision_time(root: Path, claim: dict) -> dict:
    """Restart against direct target continuation at each decision time (Tables 9 and 10)."""
    path = root / _artifact(claim)
    result = _decision_time(_digest(path), str(path))
    resolved = [tau for tau, gap in zip(result["taus"], result["gap"], strict=True) if gap[2] < 0]
    return {
        "n_parents": result["n_parents"],
        "n_clusters": result["n_clusters"],
        "taus": result["taus"],
        "restart_auc_brier": result["restart"],
        "direct_auc_brier": result["direct"],
        "base_rate_auc_brier": result["base_rate"],
        "restart_minus_direct_auc": result["gap"],
        "taus_where_direct_resolves_ahead": resolved,
        "restart_equals_parallel_continuation": result["identity"] == 0.0,
    }


def derive_trace_diagnostics(root: Path, claim: dict) -> dict:
    """Loss before the checkpoint, and whether the target has already crossed at 3/4 trace."""
    panel = _panel_for(root, claim, 0)
    return {
        "precheckpoint_loss_auc": panel["precheckpoint_loss_auc"],
        "crossed_at_three_quarters_auc": panel["crossed_auc"],
        "crossed_positives": panel["crossed_positives"],
        "crossed_negatives": panel["crossed_negatives"],
    }


# short-prefix fitted TD on 16 held-out modular parents

TD_METHODS = ("td", "full_b16", "direct_100_query", "direct_16_query", "base_rate")


@functools.lru_cache(maxsize=4)
def _fitted_td(digest: str, path: str) -> dict:
    rows = load_rows(Path(path).parent, Path(path).name)
    labels = np.asarray([int(r["outcome"]) for r in rows])
    scores = {name: np.asarray([float(r[name]) for r in rows]) for name in TD_METHODS}
    rng = np.random.default_rng(TD_SEED)
    aucs = {name: [] for name in TD_METHODS}
    briers = {name: [] for name in TD_METHODS}
    gaps = {"auc_td_minus_full": [], "auc_td_minus_direct": [], "brier_td_minus_full": []}
    strongest = []
    degenerate = 0
    for _ in range(BOOT_DRAWS):
        index = rng.integers(0, len(labels), size=len(labels))
        y = labels[index]
        sample = {name: (_auc(s[index], y), _brier(s[index], y)) for name, s in scores.items()}
        for name in TD_METHODS:
            briers[name].append(sample[name][1])
        if y.sum() in (0, len(y)):
            degenerate += 1
            continue
        for name in TD_METHODS:
            aucs[name].append(sample[name][0])
        gaps["auc_td_minus_full"].append(sample["td"][0] - sample["full_b16"][0])
        gaps["auc_td_minus_direct"].append(sample["td"][0] - sample["direct_100_query"][0])
        gaps["brier_td_minus_full"].append(sample["td"][1] - sample["full_b16"][1])
        strongest.append(
            min(
                sample["direct_100_query"][1] - sample["td"][1],
                sample["base_rate"][1] - sample["td"][1],
            )
        )
    point = {name: (_auc(s, labels), _brier(s, labels)) for name, s in scores.items()}
    td = scores["td"]
    positive, negative = td[labels == 1], td[labels == 0]
    return {
        "n_parents": len(labels),
        "positives": int(labels.sum()),
        "degenerate_draws": degenerate,
        "methods": {
            name: [point[name][0], *_interval(aucs[name]), point[name][1], *_interval(briers[name])]
            for name in TD_METHODS
        },
        "pairs": [
            int((positive[:, None] > negative[None, :]).sum()),
            int((positive[:, None] < negative[None, :]).sum()),
            int((positive[:, None] == negative[None, :]).sum()),
        ],
        "auc_td_minus_full": [
            point["td"][0] - point["full_b16"][0],
            *_interval(gaps["auc_td_minus_full"]),
        ],
        "auc_td_minus_direct": [
            point["td"][0] - point["direct_100_query"][0],
            *_interval(gaps["auc_td_minus_direct"]),
        ],
        "brier_td_minus_full": [
            point["td"][1] - point["full_b16"][1],
            *_interval(gaps["brier_td_minus_full"]),
        ],
        "strongest_equal_cost_brier_improvement": [
            min(
                point["direct_100_query"][1] - point["td"][1],
                point["base_rate"][1] - point["td"][1],
            ),
            *_interval(strongest),
        ],
    }


def derive_fitted_td(root: Path, claim: dict) -> dict:
    """Table 12: fitted TD, the full estimate and continuation baselines (AUC and Brier)."""
    path = root / _artifact(claim)
    result = _fitted_td(_digest(path), str(path))
    methods = result["methods"]
    return {
        "n_parents": result["n_parents"],
        "positives": result["positives"],
        "fitted_td": methods["td"],
        "full_b16": methods["full_b16"],
        "direct_100_query": methods["direct_100_query"],
        "base_rate": methods["base_rate"],
        "direct_16_query": methods["direct_16_query"],
        "td_pairs_correct_reversed_tied": result["pairs"],
        "auc_td_minus_full": result["auc_td_minus_full"],
        "brier_td_minus_full": result["brier_td_minus_full"],
        "auc_td_minus_direct_100_query": result["auc_td_minus_direct"],
        "strongest_equal_cost_brier_improvement": result["strongest_equal_cost_brier_improvement"],
        "degenerate_draws": result["degenerate_draws"],
    }


# carry and reset forecasts against the parents' own outcomes


@functools.lru_cache(maxsize=4)
def _carry(digest: str, path: str) -> dict:
    rows = load_rows(Path(path).parent, Path(path).name)
    labels = np.asarray([int(r["own_outcome"]) for r in rows], float)
    reset = np.asarray([int(r["reset_k"]) / int(r["reset_b"]) for r in rows])
    carry = np.asarray([int(r["carry_k"]) / int(r["carry_b"]) for r in rows])
    assert all(r["carry_branches"].count("1") == int(r["carry_k"]) for r in rows)
    rng = np.random.default_rng(CARRY_SEED)
    index = rng.integers(0, len(rows), size=(CARRY_DRAWS, len(rows)))
    difference = carry - reset
    first = index[:BOOT_DRAWS]

    def deficit(scores: np.ndarray) -> list[float]:
        draws = [float(np.mean(scores[i] - labels[i])) for i in first]
        return [float(np.mean(scores - labels)), *_interval(draws)]

    return {
        "n_parents": len(rows),
        "own_acquisitions": int(labels.sum()),
        "reset_minus_outcome": deficit(reset),
        "carry_minus_outcome": deficit(carry),
        "carry_minus_reset": [
            float(difference.mean()),
            float(np.percentile(difference[index].mean(axis=1), 2.5)),
            float(np.percentile(difference[index].mean(axis=1), 97.5)),
        ],
        "carry_minus_reset_signs": [
            int((difference > 0).sum()),
            int((difference < 0).sum()),
            int((difference == 0).sum()),
        ],
    }


def derive_carry_calibration(root: Path, claim: dict) -> dict:
    """Forecast minus own outcome under reset (16 branches) and carry (8 branches)."""
    path = root / _artifact(claim)
    return dict(_carry(_digest(path), str(path)))


def _scored(scores: np.ndarray, labels: np.ndarray, index: np.ndarray) -> dict:
    """AUC and Brier with whole-parent intervals from the first BOOT_DRAWS resamples."""
    aucs = [_auc(scores[i], labels[i]) for i in index[:BOOT_DRAWS] if 0 < labels[i].sum() < len(i)]
    briers = [_brier(scores[i], labels[i]) for i in index[:BOOT_DRAWS]]
    return {
        "auc": _auc(scores, labels),
        "auc_ci95": _interval(aucs),
        "brier": _brier(scores, labels),
        "brier_ci95": _interval(briers),
    }


def derive_carry_scores(root: Path, claim: dict) -> dict:
    """Carry (8 branches) and reset (16 branches) forecasts scored on the parents' own runs."""
    rows = load_rows(root, _artifact(claim))
    labels = np.asarray([int(r["own_outcome"]) for r in rows])
    reset = np.asarray([int(r["reset_k"]) / int(r["reset_b"]) for r in rows])
    carry = np.asarray([int(r["carry_k"]) / int(r["carry_b"]) for r in rows])
    index = np.random.default_rng(CARRY_SEED).integers(0, len(rows), size=(CARRY_DRAWS, len(rows)))
    carry_scores = _scored(carry, labels, index)
    reset_scores = _scored(reset, labels, index)
    return {
        "n_parents": len(rows),
        "own_acquisitions": int(labels.sum()),
        "carry_branches": sorted({int(r["carry_b"]) for r in rows}),
        "reset_branches": sorted({int(r["reset_b"]) for r in rows}),
        **{f"carry_{key}": value for key, value in carry_scores.items()},
        "reset_auc": reset_scores["auc"],
        "reset_brier": reset_scores["brier"],
    }


def derive_matched_protocol(root: Path, claim: dict) -> dict:
    """Each forecast scored on a new held-out run under its own continuation protocol."""
    rows = load_rows(root, _artifact(claim, 0))
    banked = load_json(root, _artifact(claim, 1))
    states = {state["state_id"]: state for state in banked["states"]}
    for row in rows:
        state = states[row["parent"]]
        if state["checkpoint_sha256"] != row["checkpoint_sha256"]:
            raise ValueError(f"{row['parent']}: checkpoint hash differs from the reset forecast")
        if row["carry_branches"].count("1") != int(row["carry_k"]):
            raise ValueError(f"{row['parent']}: carry branch outcomes do not match carry_k")
    carry = np.asarray([int(r["carry_k"]) / int(r["carry_b"]) for r in rows])
    reset = np.asarray([float(states[r["parent"]]["q_hat"]) for r in rows])
    carry_labels = np.asarray([int(r["carry_heldout"]) for r in rows])
    reset_labels = np.asarray([int(r["reset_heldout"]) for r in rows])
    index = np.random.default_rng(CARRY_SEED).integers(0, len(rows), size=(CARRY_DRAWS, len(rows)))
    carry_scores = _scored(carry, carry_labels, index)
    reset_scores = _scored(reset, reset_labels, index)
    return {
        "n_parents": len(rows),
        "carry_branches": sorted({int(r["carry_b"]) for r in rows}),
        "reset_branches": sorted({int(states[r["parent"]]["B"]) for r in rows}),
        "carry_events": int(carry_labels.sum()),
        "carry_auc": carry_scores["auc"],
        "carry_brier": carry_scores["brier"],
        "reset_events": int(reset_labels.sum()),
        "reset_auc": reset_scores["auc"],
        "reset_auc_ci95": reset_scores["auc_ci95"],
        "reset_brier": reset_scores["brier"],
    }


register("panel_comparators", derive_panel_comparators)
register("lcpfn", derive_lcpfn)
register("fourier_synchronization", derive_fourier)
register("decision_time", derive_decision_time)
register("trace_diagnostics", derive_trace_diagnostics)
register("fitted_td", derive_fitted_td)
register("carry_calibration", derive_carry_calibration)
register("carry_scores", derive_carry_scores)
register("matched_protocol", derive_matched_protocol)


# calibration of the 93 held-out forecasts (Appendix B.2)

CALIBRATION_SEED = 20260716


def _ece_by_count(labels: np.ndarray, forecast: np.ndarray, counts: np.ndarray) -> float:
    total = 0.0
    for count in range(17):
        mask = counts == count
        if np.any(mask):
            total += float(mask.mean() * abs(forecast[mask].mean() - labels[mask].mean()))
    return total


@functools.lru_cache(maxsize=4)
def _forecast_maps(panel_digest: str, panel: str, oof_digest: str, oof: str, dt: str) -> dict:
    rows = load_rows(Path(panel).parent, Path(panel).name)
    labels = np.asarray([int(r["outcome"]) for r in rows])
    q = np.asarray([float(r["committor"]) for r in rows])
    clusters = np.asarray([r["cluster_id"] for r in rows])
    systems = [r["system"] for r in rows]
    counts = np.round(q * 16).astype(int)

    # fixed Jeffreys map (k + 1/2) / 17, with a whole-cluster bootstrap of its ECE
    jeffreys = (counts + 0.5) / 17
    realised = np.where(labels == 1, jeffreys, 1 - jeffreys)
    unique = np.unique(clusters)
    members = {cluster: np.flatnonzero(clusters == cluster) for cluster in unique}
    rng = np.random.default_rng(CALIBRATION_SEED)
    eces = []
    for _ in range(BOOT_DRAWS):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        index = np.concatenate([members[cluster] for cluster in chosen])
        eces.append(_ece_by_count(labels[index], jeffreys[index], counts[index]))

    # stored out-of-fold predictions of the fitted maps
    oof_rows = load_rows(Path(oof).parent, Path(oof).name)
    assert [r["parent_id"] for r in oof_rows] == [r["parent_id"] for r in rows]
    fitted = {
        name: _auc(np.asarray([float(r[name]) for r in oof_rows]), labels)
        for name in ("platt", "beta_jeffreys", "isotonic", "venn_abers")
    }

    # forecast minus outcome, with the variance of both the 16-branch estimate and the outcome
    deficit = float(np.mean(q - labels))
    variance = (17 / 16) * ((16 / 15) * float(np.sum(q * (1 - q)))) / len(q) ** 2
    by_system = {s: float(np.mean((q - labels)[[x == s for x in systems]])) for s in systems}

    # Brier skill against a constant forecast at the base rate, whole-cluster bootstrap
    dt_rows = [r for r in load_rows(Path(dt).parent, Path(dt).name) if r["tau"] == "1.0"]
    scores = np.asarray([float(r["restart_16"]) for r in dt_rows])
    outcomes = np.asarray([int(r["outcome"]) for r in dt_rows])
    blocks: dict[str, list[int]] = {}
    for index, cluster in enumerate(r["cluster_id"] for r in dt_rows):
        blocks.setdefault(cluster, []).append(index)
    groups = list(blocks.values())
    rng = np.random.default_rng(CALIBRATION_SEED)
    skills = []
    for _ in range(BOOT_DRAWS):
        weights = np.zeros(len(dt_rows))
        for pick in rng.integers(0, len(groups), size=len(groups)):
            weights[groups[int(pick)]] += 1
        brier = float(np.sum(weights * (scores - outcomes) ** 2) / weights.sum())
        base = float(np.sum(weights * (1 / 3 - outcomes) ** 2) / weights.sum())
        skills.append(1 - brier / base)
    base_rate = float(outcomes.mean())
    skill = 1 - _brier(scores, outcomes) / (base_rate * (1 - base_rate))
    return {
        "jeffreys_log_loss": float(-np.mean(np.log(realised))),
        "jeffreys_ece": _ece_by_count(labels, jeffreys, counts),
        "jeffreys_ece_ci95": _interval(eces),
        "jeffreys_brier": _brier(jeffreys, labels),
        "jeffreys_auc": _auc(jeffreys, labels),
        "fitted_map_auc": [fitted[n] for n in ("platt", "beta_jeffreys", "isotonic", "venn_abers")],
        "fitted_map_auc_change": [
            fitted[n] - _auc(q, labels)
            for n in ("platt", "beta_jeffreys", "isotonic", "venn_abers")
        ],
        "matched_protocol_expected_brier": float(np.mean(q * (1 - q))),
        "forecast_minus_outcome": deficit,
        "forecast_minus_outcome_se": float(np.sqrt(variance)),
        "forecast_minus_outcome_z": deficit / float(np.sqrt(variance)),
        "negative_cohorts": sum(value < 0 for value in by_system.values()),
        "zero_cohorts": sum(value == 0 for value in by_system.values()),
        "brier_skill_vs_base_rate": skill,
        "brier_skill_vs_base_rate_ci95": [
            float(v) for v in np.percentile(skills, [2.5, 97.5], method="linear")
        ],
    }


def derive_forecast_maps(root: Path, claim: dict) -> dict:
    """Jeffreys and fitted calibration maps, the forecast-outcome gap, and Brier skill."""
    panel, oof, dt = (root / _artifact(claim, i) for i in range(3))
    return dict(_forecast_maps(_digest(panel), str(panel), _digest(oof), str(oof), str(dt)))


# the same forecasts rebuilt from fewer branches (exact hypergeometric subsamples)

REDUCED_BUDGET_SEED = 20260806
REDUCED_BUDGET_DRAWS = 5_000


@functools.lru_cache(maxsize=None)
def _bin_two_sided_p(value: float, n: int, k: int) -> float:
    from scipy import stats

    return float(min(1.0, 2 * min(stats.binom.cdf(k, n, value), stats.binom.sf(k - 1, n, value))))


@functools.lru_cache(maxsize=None)
def _bin_mass_above(value: float, n: int, min_p: float) -> float:
    from scipy import stats

    ks = np.arange(n + 1)
    pj = np.minimum(
        1.0, 2 * np.minimum(stats.binom.cdf(ks, n, value), stats.binom.sf(ks - 1, n, value))
    )
    return float(stats.binom.pmf(ks[pj > min_p], n, value).sum())


def _global_calibration_p(forecast: np.ndarray, labels: np.ndarray) -> float:
    """Exact global p-value of the min-p test of perfect calibration over forecast bins."""
    spec = [
        (float(v), int((forecast == v).sum()), int(labels[forecast == v].sum()))
        for v in np.unique(forecast)
    ]
    min_p = min(1.0, *(_bin_two_sided_p(v, n, k) for v, n, k in spec))
    if min_p == 0.0:
        return 0.0
    above = 1.0
    for v, n, _ in spec:
        above *= _bin_mass_above(v, n, min_p)
    return float(1.0 - above)


@functools.lru_cache(maxsize=4)
def _reduced_budget(digest: str, path: str) -> dict:
    from scipy.stats import spearmanr

    rows = load_rows(Path(path).parent, Path(path).name)
    q16 = np.asarray([float(r["forecast_q"]) for r in rows])
    labels = np.asarray([int(r["outcome"]) for r in rows], float)
    counts = np.round(q16 * 16).astype(int)
    out = {"budgets": [16, 8, 4, 2], "spearman_mean": [], "rejected_fraction": []}
    for budget in out["budgets"]:
        rng = np.random.default_rng(REDUCED_BUDGET_SEED + budget)
        spearman, rejected = [], []
        pseudo = budget / 16
        for _ in range(REDUCED_BUDGET_DRAWS):
            draw = rng.hypergeometric(counts, 16 - counts, budget)
            spearman.append(spearmanr(draw / budget, q16).statistic)
            scaled = (draw + pseudo) / (budget + 2 * pseudo)
            rejected.append(_global_calibration_p(scaled, labels) < 0.05)
        out["spearman_mean"].append(float(np.mean(spearman)))
        out["rejected_fraction"].append(float(np.mean(rejected)))
    return out


def derive_reduced_budget(root: Path, claim: dict) -> dict:
    """Ranking and budget-scaled calibration when each forecast uses 8, 4 or 2 branches."""
    path = root / _artifact(claim)
    result = _reduced_budget(_digest(path), str(path))
    return {
        "budgets": result["budgets"],
        "spearman_with_16_branch_forecast": result["spearman_mean"],
        "budget_scaled_calibration_rejected_fraction": result["rejected_fraction"],
        "max_rejected_fraction": max(result["rejected_fraction"]),
    }


# the survey inventory of named emergence predictors (Appendix C)


def derive_survey_inventory(root: Path, claim: dict) -> dict:
    """Class codes: E already benchmarked, C newly implementable here, A, X-data, X-task, X-spec
    not admissible (adjacent method, missing records, undefined task, or unspecified score)."""
    rows = load_rows(root, _artifact(claim))
    codes = [r["class"] for r in rows]
    return {
        "entries": len(rows),
        "distinct_ids": len({r["id"] for r in rows}),
        "benchmarked": sum(code.startswith(("C", "E")) for code in codes),
        "newly_benchmarked": sum(code.startswith("C") for code in codes),
        "previously_benchmarked": sum(code.startswith("E") for code in codes),
        "not_admissible": sum(not code.startswith(("C", "E")) for code in codes),
    }


register("forecast_maps", derive_forecast_maps)
register("reduced_budget", derive_reduced_budget)
register("survey_inventory", derive_survey_inventory)


def derive_cohort_scores(root: Path, claim: dict) -> dict:
    """Held-out scores by cohort and pooled (Table 4): parents, acquired, AUC, Brier, base rate."""
    rows = load_rows(root, _artifact(claim))
    systems = list(dict.fromkeys(r["system"] for r in rows)) + ["pooled"]
    out = {"cohorts": systems, "parents_acquired_auc_brier_base_rate_brier": []}
    for system in systems:
        part = [r for r in rows if system == "pooled" or r["system"] == system]
        labels = np.asarray([int(r["outcome"]) for r in part])
        q = np.asarray([float(r["committor"]) for r in part])
        rate = float(labels.mean())
        out["parents_acquired_auc_brier_base_rate_brier"].append(
            [len(part), int(labels.sum()), _auc(q, labels), _brier(q, labels), rate * (1 - rate)]
        )
    return out


register("cohort_scores", derive_cohort_scores)


def _cluster_arrangement_counts(part: list[dict]) -> dict[int, int]:
    """Doubled U over the distinct ways to move whole sibling-pair outcome patterns between pairs.

    Singleton clusters keep their outcome; each pair keeps its (first, second) pattern.
    """
    clusters: dict[str, list[dict]] = {}
    for row in part:
        clusters.setdefault(row["cluster_id"], []).append(row)
    pairs = [rows for rows in clusters.values() if len(rows) > 1]
    singles = [rows[0] for rows in clusters.values() if len(rows) == 1]
    patterns = [tuple(int(r["outcome"]) for r in rows) for rows in pairs]
    scores = [float(r["committor"]) for rows in pairs for r in rows]
    scores += [float(r["committor"]) for r in singles]
    fixed = [int(r["outcome"]) for r in singles]
    counts: dict[int, int] = {}
    for arrangement in set(itertools.permutations(patterns)):
        labels = [label for pattern in arrangement for label in pattern] + fixed
        u = doubled_u(scores, labels)
        counts[u] = counts.get(u, 0) + 1
    return counts


def derive_panel_exact(root: Path, claim: dict) -> dict:
    """Exact cluster-preserving permutation test of the pooled 93-parent forecast.

    Outcomes are permuted only within each system. Where every parent is its own
    initialization, all C(n, k) assignments are counted; in S5, whole sibling-pair
    patterns are moved between pairs. The statistic is the stratified Mann-Whitney U.
    """
    rows = load_rows(root, _artifact(claim))
    systems = list(dict.fromkeys(r["system"] for r in rows))
    null = {0: 1}
    observed = 0
    attainable = 0
    per_system = []
    arrangements = {}
    for system in systems:
        part = [r for r in rows if r["system"] == system]
        scores = [float(r["committor"]) for r in part]
        labels = [int(r["outcome"]) for r in part]
        positives = sum(labels)
        u = doubled_u(scores, labels)
        observed += u
        attainable += 2 * positives * (len(part) - positives)
        if len({r["cluster_id"] for r in part}) == len(part):
            counts = exact_u_counts(scores, positives)
        else:
            counts = _cluster_arrangement_counts(part)
            arrangements[system] = sum(counts.values())
        null = convolve_counts(null, counts)
        per_system.append([len(part), positives, u / (2 * positives * (len(part) - positives))])
    total = sum(null.values())
    extreme = sum(ways for u, ways in null.items() if u >= observed)
    return {
        "systems": systems,
        "parents_acquired_auc": per_system,
        "n_parents": len(rows),
        "n_clusters": len({r["cluster_id"] for r in rows}),
        "cluster_arrangements": arrangements,
        "u": observed / 2,
        "attainable_u": attainable // 2,
        "stratified_auc": observed / attainable,
        "assignments": total,
        "at_least_as_extreme": extreme,
        "p": extreme / total,
    }


register("panel_exact_permutation", derive_panel_exact)
