#!/usr/bin/env python3
"""Fixed analysis for the seed-4 step-1000 parent: pulse vs matched sham at each dose,
plus the recovery arms. Usage: analyze_recovery.py OUT_DIR RESULT.json"""

import argparse
import json
import statistics as st
from pathlib import Path

from scipy.stats import fisher_exact, ttest_ind

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("out_dir", type=Path, help="directory written by run_steer.py")
parser.add_argument("result", type=Path, help="result file to write")
args = parser.parse_args()
out = args.out_dir
dest = args.result
rows = [
    json.load(open(p))
    for p in sorted((out / "branches").glob("parent4_step1000_*.json"))
    if not json.load(open(p)).get("test_only")
]
ARMS = {
    "control_fresh": lambda r: r["arm"] == "control" and r["data_order_seed"] >= 20275001,
    "screen": lambda r: r["arm"] == "control" and r["data_order_seed"] < 20275001,
    "pulse_30pct_50u": lambda r: r["arm"] == "pulse" and r["data_order_seed"] < 20276000,
    "sham_30pct_50u": lambda r: r["arm"] == "sham" and r["data_order_seed"] < 20275000,
    "pulse_100pct_50u": lambda r: (
        r["arm"] == "pulse" and 20276000 < r["data_order_seed"] < 20277000
    ),
    "sham_100pct_50u": lambda r: r["arm"] == "sham" and 20278000 < r["data_order_seed"] < 20279000,
    "pulse_30pct_250u": lambda r: (
        r["arm"] == "pulse" and 20277000 < r["data_order_seed"] < 20278000
    ),
    "sham_30pct_250u": lambda r: r["arm"] == "sham" and r["data_order_seed"] > 20279000,
}
READ = ("random_half24_seed1730", "random_half96_seed1731", "natural_half48_seed1732")
arms = {}
for name, sel in ARMS.items():
    rs = [r for r in rows if sel(r)]
    if not rs:
        continue
    end = [r["trajectory"][-1]["score_nats"] for r in rs]
    arms[name] = {
        "n": len(rs),
        "acquired": sum(r["event_at_endpoint"] for r in rs),
        "order_seeds": sorted(r["data_order_seed"] for r in rs),
        "injection": rs[0]["injection"],
        "endpoint_mean": st.mean(end),
        "endpoint_min": min(end),
        "endpoint_max": max(end),
        "endpoint_values": end,
        "trajectory_mean_by_step": {
            str(t["global_step"]): st.mean(r["trajectory"][i]["score_nats"] for r in rs)
            for i, t in enumerate(rs[0]["trajectory"])
        },
        "training_loss_endpoint_mean": st.mean(r["trajectory"][-1]["training_loss"] for r in rs),
        "secondary_mean": {
            k: st.mean(r["secondary_readouts_at_endpoint"][k]["score_nats"] for r in rs)
            for k in READ
        },
        "secondary_values": {
            k: [r["secondary_readouts_at_endpoint"][k]["score_nats"] for r in rs] for k in READ
        },
    }


def contrast(a, b):
    A, B = arms[a], arms[b]
    p = fisher_exact(
        [[A["acquired"], A["n"] - A["acquired"]], [B["acquired"], B["n"] - B["acquired"]]]
    )[1]
    d = A["endpoint_mean"] - B["endpoint_mean"]
    t = ttest_ind(A["endpoint_values"], B["endpoint_values"], equal_var=False)
    disjoint = max(A["endpoint_values"]) < min(B["endpoint_values"]) or min(
        A["endpoint_values"]
    ) > max(B["endpoint_values"])
    sec = {k: A["secondary_mean"][k] - B["secondary_mean"][k] for k in READ}
    return {
        "acquired": [A["acquired"], A["n"], B["acquired"], B["n"]],
        "fisher_two_sided_p": p,
        "endpoint_diff_nats": d,
        "welch_t": float(t.statistic),
        "welch_p": float(t.pvalue),
        "endpoint_ranges_disjoint": disjoint,
        "training_loss_diff": A["training_loss_endpoint_mean"] - B["training_loss_endpoint_mean"],
        "secondary_diff": sec,
    }


contrasts = {}
for dose in ("30pct_50u", "100pct_50u", "30pct_250u"):
    if f"pulse_{dose}" in arms and f"sham_{dose}" in arms:
        contrasts[f"pulse_minus_sham_{dose}"] = contrast(f"pulse_{dose}", f"sham_{dose}")
    if f"pulse_{dose}" in arms:
        contrasts[f"pulse_minus_control_{dose}"] = contrast(f"pulse_{dose}", "control_fresh")
    if f"sham_{dose}" in arms:
        contrasts[f"sham_minus_control_{dose}"] = contrast(f"sham_{dose}", "control_fresh")
for name, a in arms.items():
    print(
        f"{name:18s} n={a['n']} acq={a['acquired']} end={a['endpoint_mean']:+.3f} [{a['endpoint_min']:+.3f},{a['endpoint_max']:+.3f}] loss={a['training_loss_endpoint_mean']:.3f} "
        + " ".join(f"{k[:7]}={v:+.2f}" for k, v in a["secondary_mean"].items())
    )
for k, c in contrasts.items():
    print(
        f"{k}: acq {c['acquired'][0]}/{c['acquired'][1]} vs {c['acquired'][2]}/{c['acquired'][3]} Fisher p={c['fisher_two_sided_p']:.2e} | endpoint diff {c['endpoint_diff_nats']:+.3f} nats Welch p={c['welch_p']:.1e} disjoint={c['endpoint_ranges_disjoint']} | loss diff {c['training_loss_diff']:+.3f} | natural {c['secondary_diff']['natural_half48_seed1732']:+.2f} r24 {c['secondary_diff']['random_half24_seed1730']:+.2f} r96 {c['secondary_diff']['random_half96_seed1731']:+.2f}"
    )
json.dump(
    {
        "parent": {
            "seed": 4,
            "step": 1000,
            "source": "EleutherAI/pythia-14m-seed4 revision step1000",
        },
        "threshold_nats": -2.5,
        "endpoint_step": 1750,
        "arms": arms,
        "contrasts": contrasts,
        "n_branches": len(rows),
    },
    open(dest, "w"),
    indent=1,
)
