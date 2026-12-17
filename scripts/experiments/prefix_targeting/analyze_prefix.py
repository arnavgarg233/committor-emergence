#!/usr/bin/env python3
"""Fixed analysis for the prefix-targeting experiment. Usage: analyze_prefix.py OUT_DIR RESULTS.json"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("out_dir", type=Path, help="directory written by prefix_experiment.py")
parser.add_argument("result", type=Path, help="results file to write")
args = parser.parse_args()
out = args.out_dir
dest = args.result
STUDY = "committor-prefix-targeting-20260917-v1"
SLOTS = 57
B = 16
COHORT = [
    f"seed_{s}" for block in ((1400, 1424), (1500, 1524), (1600, 1624)) for s in range(*block)
]
rows = {}
for p in COHORT:
    d = out / p
    reset = [json.load(open(d / f"reset_{b:02d}.json"))["outcome"] for b in range(B)]
    own = json.load(open(d / "own.json"))
    t100 = json.load(open(d / "pulse100.json"))
    t26 = json.load(open(d / "pulse_prefix.json"))
    rows[p] = {
        "q_hat": sum(reset) / B,
        "k": sum(reset),
        "C": own["outcome"],
        "own_event": own["event_step_absolute"],
        "crossed_by_prefix": own["acquired_by_prefix_step"],
        "T100": t100["outcome"],
        "T2600": t26["outcome"],
    }


def tie_key(p):
    return hashlib.sha256(f"{STUDY}|tie|{p}".encode()).hexdigest()


order_committor = sorted(COHORT, key=lambda p: (rows[p]["q_hat"], tie_key(p)))
committor_set = set(order_committor[:SLOTS])
uncrossed = sorted([p for p in COHORT if not rows[p]["crossed_by_prefix"]], key=tie_key)
crossed = sorted([p for p in COHORT if rows[p]["crossed_by_prefix"]], key=tie_key)
prefix_set = set((uncrossed + crossed)[:SLOTS])


def acquisitions(selected, arm):
    return {p: (rows[p][arm] if p in selected else rows[p]["C"]) for p in COHORT}


policies = {
    "committor_100": acquisitions(committor_set, "T100"),
    "prefix_2600": acquisitions(prefix_set, "T2600"),
    "committor_2600": acquisitions(committor_set, "T2600"),
    "prefix_set_pulsed_at_100": acquisitions(prefix_set, "T100"),
    "untreated": {p: rows[p]["C"] for p in COHORT},
    "treat_all_100": {p: rows[p]["T100"] for p in COHORT},
    "treat_all_2600": {p: rows[p]["T2600"] for p in COHORT},
}
n = len(COHORT)
sumC = sum(rows[p]["C"] for p in COHORT)
random_exp = {
    "random_100": sumC + SLOTS / n * sum(rows[p]["T100"] - rows[p]["C"] for p in COHORT),
    "random_2600": sumC + SLOTS / n * sum(rows[p]["T2600"] - rows[p]["C"] for p in COHORT),
}
rng = np.random.default_rng(0)


def paired(a, b):
    d = np.array([policies[a][p] - policies[b][p] for p in COHORT], float)
    boots = [rng.choice(d, n, replace=True).mean() for _ in range(20000)]
    return {
        "mean": float(d.mean()),
        "sum": float(d.sum()),
        "bootstrap_95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "positive": int((d > 0).sum()),
        "negative": int((d < 0).sum()),
        "tied": int((d == 0).sum()),
    }


contrasts = {
    k: paired(*k.split("_minus_"))
    for k in (
        "committor_100_minus_prefix_2600",
        "committor_100_minus_committor_2600",
        "prefix_2600_minus_committor_2600",
        "committor_100_minus_prefix_set_pulsed_at_100",
    )
}
summary = {
    "n_parents": n,
    "slots": SLOTS,
    "acquisitions": {k: int(sum(v.values())) for k, v in policies.items()},
    "random_expectation": random_exp,
    "crossed_by_prefix_step": len(crossed),
    "committor_set_size": len(committor_set),
    "prefix_set_size": len(prefix_set),
    "overlap_committor_prefix": len(committor_set & prefix_set),
    "q_hat_histogram": {
        str(v): sum(1 for p in COHORT if rows[p]["q_hat"] == v)
        for v in sorted(set(rows[p]["q_hat"] for p in COHORT))
    },
    "forecast_auc_vs_own": None,
    "contrasts": contrasts,
}
q = np.array([rows[p]["q_hat"] for p in COHORT])
y = np.array([rows[p]["C"] for p in COHORT])
pos, neg = q[y == 1], q[y == 0]
if len(pos) and len(neg):
    summary["forecast_auc_vs_own"] = float(
        (
            sum(1 for a in pos for b in neg if a > b)
            + 0.5 * sum(1 for a in pos for b in neg if a == b)
        )
        / (len(pos) * len(neg))
    )
for k, v in summary["acquisitions"].items():
    print(f"{k:28s} {v}/72")
print("random", {k: round(v, 2) for k, v in random_exp.items()})
print(
    "crossed by 2600:",
    len(crossed),
    "| overlap of sets:",
    summary["overlap_committor_prefix"],
    "| forecast AUC vs own:",
    summary["forecast_auc_vs_own"],
)
for k, c in contrasts.items():
    print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in c.items()})
json.dump(
    {
        "study": STUDY,
        "per_parent": rows,
        "committor_set": sorted(committor_set),
        "prefix_set": sorted(prefix_set),
        "summary": summary,
    },
    open(dest, "w"),
    indent=1,
)
