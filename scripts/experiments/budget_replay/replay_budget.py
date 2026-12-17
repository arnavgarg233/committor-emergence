#!/usr/bin/env python3
"""Replay the sealed forecast-guided allocation rule with per-parent forecasts
recomputed from random subsamples of B = 4 and B = 8 of the 16 stored branches.

Reads the allocation experiment outputs and writes results.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ART = Path("allocation")  # set from the command line
OUT = Path(".")

# constants from allocation_common.py
STUDY_LABEL = "committor-allocation-20260812T233153Z-v1"
GUIDANCE_TIE_LABEL = STUDY_LABEL + "|guidance-tie-order"
POLICY_THRESHOLD = 1 / 16
INTERVENTION_BUDGET_CAP = 57
TREATMENT = "diversity_k10_w50"
CONTROL = "baseline_w50"
FULL_B = 16

SEED = 0
N_SUBSAMPLES = 500
BUDGETS = (4, 8)
REFERENCE_RANDOM_EXPECTATION = 55.583333333333336


def order_digest(parent: str, label: str) -> str:
    return hashlib.sha256(f"{label}|{parent}".encode()).hexdigest()


def guidance_order(rows: list[dict]) -> list[str]:
    # same as allocation_common.guidance_order
    return [
        row["parent"]
        for row in sorted(
            rows,
            key=lambda row: (
                float(row["q_hat"]),
                order_digest(row["parent"], GUIDANCE_TIE_LABEL),
                row["parent"],
            ),
        )
    ]


def sealed_rule(q_by_parent: dict[str, float]) -> list[str]:
    # run_allocation.seal_allocation lines 339-340:
    #   eligible = [row for row in rows if row["q_hat"] <= POLICY_THRESHOLD]
    #   guided = guidance_order(eligible)[:INTERVENTION_BUDGET_CAP]
    rows = [{"parent": p, "q_hat": q} for p, q in q_by_parent.items()]
    eligible = [row for row in rows if row["q_hat"] <= POLICY_THRESHOLD]
    return guidance_order(eligible)[:INTERVENTION_BUDGET_CAP]


def auc(scores, labels) -> float | None:
    # tie-corrected AUC, as in analyze_allocation.auc
    positive = [s for s, label in zip(scores, labels) if label == 1]
    negative = [s for s, label in zip(scores, labels) if label == 0]
    if not positive or not negative:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in positive for n in negative)
    return wins / (len(positive) * len(negative))


def main() -> None:
    global ART, OUT
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "allocation_dir",
        type=Path,
        help="allocation experiment outputs (ALLOCATION_SEAL.json, forecasts/, deployments/)",
    )
    parser.add_argument("out_dir", type=Path, help="directory for results.json")
    args = parser.parse_args()
    ART, OUT = args.allocation_dir, args.out_dir
    seal = json.load(open(ART / "ALLOCATION_SEAL.json"))
    parents = [row["parent"] for row in seal["rows"]]
    assert len(parents) == 72
    original_guided = set(seal["guided_selected"])
    assert len(original_guided) == 57

    # Per-branch forecast outcomes.
    branches = {}
    for p in parents:
        path = ART / "forecasts" / p / f"allocation_cpu_{p}_branches.jsonl"
        rows = [json.loads(line) for line in open(path) if line.strip()]
        rows.sort(key=lambda r: r["branch"])
        assert [r["branch"] for r in rows] == list(range(FULL_B))
        branches[p] = np.array([int(bool(r["icl_acquired"])) for r in rows], dtype=int)

    # Per-parent arm outcomes from the deployment files, cross-checked against
    # per_parent_outcomes.csv and RESULTS.json per_parent.
    T, C = {}, {}
    for p in parents:
        T[p] = int(json.load(open(ART / "deployments" / p / f"{TREATMENT}.json"))["outcome"])
        C[p] = int(json.load(open(ART / "deployments" / p / f"{CONTROL}.json"))["outcome"])
    csv_rows = {r["parent"]: r for r in csv.DictReader(open(ART / "per_parent_outcomes.csv"))}
    results = json.load(open(ART / "RESULTS.json"))
    res_rows = {r["parent"]: r for r in results["per_parent"]}
    seal_rows = {r["parent"]: r for r in seal["rows"]}
    for p in parents:
        assert int(csv_rows[p]["T"]) == T[p] and int(csv_rows[p]["C"]) == C[p]
        assert res_rows[p]["T"] == T[p] and res_rows[p]["C"] == C[p]
        assert int(branches[p].sum()) == seal_rows[p]["k"]
        assert abs(branches[p].mean() - seal_rows[p]["q_hat"]) < 1e-12

    # check the stored allocation and numbers at B = 16
    q16 = {p: float(branches[p].mean()) for p in parents}
    guided16 = sealed_rule(q16)
    assert set(guided16) == original_guided, "sealed rule did not reproduce the seal"
    G16 = sum(T[p] if p in original_guided else C[p] for p in parents)
    labels = [C[p] for p in parents]
    auc16 = auc([q16[p] for p in parents], labels)
    sumC = sum(C.values())
    sumTmC = sum(T[p] - C[p] for p in parents)

    def exact_random_expectation(k: int) -> float:
        # analyze_allocation.exact_random_expectation, in counts:
        # n * (control_rate + (k/n) * mean(T - C))
        return sumC + k * sumTmC / 72

    assert abs(exact_random_expectation(57) - REFERENCE_RANDOM_EXPECTATION) < 1e-9
    assert G16 == 63 and abs(auc16 - results["forecast_score"]["fresh_cpu_reset_auc"]) < 1e-12

    out = {
        "artifact": str(ART),
        "files_and_fields": {
            "per_branch_forecast_outcomes": "forecasts/<parent>/allocation_cpu_<parent>_branches.jsonl, field icl_acquired (16 rows per parent, field branch 0..15); shard0 copies are byte-identical",
            "per_parent_intervention_outcome": f"deployments/<parent>/{TREATMENT}.json, field outcome (= T in per_parent_outcomes.csv and RESULTS.json per_parent)",
            "per_parent_continuation_outcome": f"deployments/<parent>/{CONTROL}.json, field outcome (= C in per_parent_outcomes.csv and RESULTS.json per_parent)",
            "sealed_forecast_and_allocation": "ALLOCATION_SEAL.json rows[].{parent,k,B,q_hat,threshold_eligible,guided_selected}, guided_selected[]",
            "rule_source": "run_allocation.py seal_allocation (eligible = q_hat <= POLICY_THRESHOLD; guided = guidance_order(eligible)[:57]); allocation_common.guidance_order and order_digest",
        },
        "rule": {
            "threshold_inclusive": POLICY_THRESHOLD,
            "budget_cap": INTERVENTION_BUDGET_CAP,
            "order": "increasing q_hat, ties by sha256('"
            + GUIDANCE_TIE_LABEL
            + "|<parent>'), then parent id; first min(57, n_eligible) treated",
            "policy_outcome": "T if allocated else C, per parent",
        },
        "reproduction_at_B16": {
            "guided_set_matches_seal": True,
            "guided_acquisitions": G16,
            "forecast_auc_vs_C": auc16,
            "registered_auc": results["forecast_score"]["fresh_cpu_reset_auc"],
            "exact_random_expectation_at_k57": exact_random_expectation(57),
            "sum_C": sumC,
            "sum_T": sum(T.values()),
            "n_eligible": seal["n_threshold_eligible"],
        },
        "subsampling": {
            "rng": "numpy.random.default_rng(0), fresh generator per budget",
            "seed": SEED,
            "n_subsamples_per_budget": N_SUBSAMPLES,
            "draw": "per parent, rng.choice(16, B, replace=False), parents in seal row order",
        },
        "budgets": {},
    }

    for B in BUDGETS:
        rng = np.random.default_rng(SEED)
        acq, acq_variant, aucs, overlaps, ks, n_elig, exp_matched = [], [], [], [], [], [], []
        exceed_reference = exceed_matched = 0
        exceed_reference_variant = 0
        overlaps_variant, ks_variant = [], []
        for _ in range(N_SUBSAMPLES):
            q = {}
            for p in parents:
                idx = rng.choice(FULL_B, B, replace=False)
                q[p] = float(branches[p][idx].mean())
            # Identical sealed rule (threshold 1/16 inclusive).
            sel = set(sealed_rule(q))
            k = len(sel)
            g = sum(T[p] if p in sel else C[p] for p in parents)
            acq.append(g)
            ks.append(k)
            n_elig.append(sum(v <= POLICY_THRESHOLD for v in q.values()))
            overlaps.append(len(sel & original_guided))
            e = exact_random_expectation(k)
            exp_matched.append(e)
            exceed_reference += g > REFERENCE_RANDOM_EXPECTATION
            exceed_matched += g > e
            aucs.append(auc([q[p] for p in parents], labels))
            # Labeled variant, NOT the sealed rule: threshold scaled to 1/B so
            # that "at most one acquired branch" stays eligible as at B = 16.
            rows = [{"parent": p, "q_hat": v} for p, v in q.items()]
            elig_v = [r for r in rows if r["q_hat"] <= 1 / B + 1e-12]
            sel_v = set(guidance_order(elig_v)[:INTERVENTION_BUDGET_CAP])
            g_v = sum(T[p] if p in sel_v else C[p] for p in parents)
            acq_variant.append(g_v)
            ks_variant.append(len(sel_v))
            overlaps_variant.append(len(sel_v & original_guided))
            exceed_reference_variant += g_v > REFERENCE_RANDOM_EXPECTATION

        a = np.array(acq, dtype=float)
        au = np.array(aucs, dtype=float)
        av = np.array(acq_variant, dtype=float)
        out["budgets"][str(B)] = {
            "sealed_rule": {
                "acquisitions_mean": float(a.mean()),
                "acquisitions_p2.5": float(np.percentile(a, 2.5)),
                "acquisitions_p97.5": float(np.percentile(a, 97.5)),
                "acquisitions_min": int(a.min()),
                "acquisitions_max": int(a.max()),
                "acquisition_count_histogram": {
                    str(int(v)): int(c) for v, c in zip(*np.unique(a, return_counts=True))
                },
                "fraction_exceeding_registered_random_expectation_55.58": exceed_reference
                / N_SUBSAMPLES,
                "fraction_exceeding_exact_random_expectation_at_realized_k": exceed_matched
                / N_SUBSAMPLES,
                "exact_random_expectation_at_realized_k_mean": float(np.mean(exp_matched)),
                "realized_k_mean": float(np.mean(ks)),
                "realized_k_min": int(min(ks)),
                "realized_k_max": int(max(ks)),
                "realized_k_histogram": {
                    str(int(v)): int(c) for v, c in zip(*np.unique(ks, return_counts=True))
                },
                "n_eligible_mean": float(np.mean(n_elig)),
                "n_eligible_min": int(min(n_elig)),
                "n_eligible_max": int(max(n_elig)),
                "overlap_with_original_57_mean": float(np.mean(overlaps)),
                "overlap_with_original_57_min": int(min(overlaps)),
                "overlap_with_original_57_max": int(max(overlaps)),
            },
            "forecast_auc_vs_C": {
                "mean": float(au.mean()),
                "p2.5": float(np.percentile(au, 2.5)),
                "p97.5": float(np.percentile(au, 97.5)),
                "min": float(au.min()),
                "max": float(au.max()),
            },
            "variant_threshold_scaled_to_1_over_B_NOT_SEALED": {
                "threshold_inclusive": 1 / B,
                "acquisitions_mean": float(av.mean()),
                "acquisitions_p2.5": float(np.percentile(av, 2.5)),
                "acquisitions_p97.5": float(np.percentile(av, 97.5)),
                "fraction_exceeding_registered_random_expectation_55.58": exceed_reference_variant
                / N_SUBSAMPLES,
                "realized_k_mean": float(np.mean(ks_variant)),
                "realized_k_min": int(min(ks_variant)),
                "realized_k_max": int(max(ks_variant)),
                "overlap_with_original_57_mean": float(np.mean(overlaps_variant)),
            },
        }

    # Negative control: permute the forecast-to-parent mapping at full B = 16
    # and rerun the identical rule. If the replay machinery is falsifiable the
    # guided count must fall to about the exact random expectation.
    rng = np.random.default_rng(SEED)
    ctrl = []
    for _ in range(N_SUBSAMPLES):
        perm = rng.permutation(len(parents))
        qp = {parents[i]: q16[parents[j]] for i, j in enumerate(perm)}
        sel = set(sealed_rule(qp))
        ctrl.append(sum(T[p] if p in sel else C[p] for p in parents))
    c = np.array(ctrl, dtype=float)
    out["negative_control_permuted_forecasts_B16"] = {
        "description": "forecasts permuted across parents, sealed rule applied, outcomes unchanged",
        "acquisitions_mean": float(c.mean()),
        "acquisitions_p2.5": float(np.percentile(c, 2.5)),
        "acquisitions_p97.5": float(np.percentile(c, 97.5)),
        "fraction_exceeding_registered_random_expectation_55.58": float(
            (c > REFERENCE_RANDOM_EXPECTATION).mean()
        ),
        "fraction_reaching_63": float((c >= 63).mean()),
    }

    with open(OUT / "results.json", "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(out["reproduction_at_B16"], indent=1))
    for B in BUDGETS:
        print(B, json.dumps(out["budgets"][str(B)], indent=1))
    print("control", json.dumps(out["negative_control_permuted_forecasts_B16"], indent=1))


if __name__ == "__main__":
    main()
