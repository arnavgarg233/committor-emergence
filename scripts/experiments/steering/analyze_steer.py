#!/usr/bin/env python3
"""Fixed analysis for the steering experiment. Usage: analyze_steer.py OUT_DIR [--json RESULT.json]"""

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, fisher_exact

PARENTS = [(s, 512) for s in range(10)] + [(s, 1000) for s in (0, 4, 5, 6, 7, 8, 9)]
READOUTS = ("random_half24_seed1730", "random_half96_seed1731", "natural_half48_seed1732")


def wilson(x, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = x / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def newcombe(x1, n1, x2, n2):
    """Newcombe hybrid score 95% interval for p1 - p2."""
    p1, p2 = x1 / n1, x2 / n2
    l1, u1 = wilson(x1, n1)
    l2, u2 = wilson(x2, n2)
    d = p1 - p2
    return (
        d,
        d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2),
        d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2),
    )


def main():
    out = Path(sys.argv[1])
    result_path = Path(sys.argv[sys.argv.index("--json") + 1]) if "--json" in sys.argv else None
    rows = [json.load(open(p)) for p in sorted((out / "branches").glob("*.json"))]
    rows = [r for r in rows if not r.get("test_only")]
    per_parent = []
    for i, (seed, step) in enumerate(PARENTS):
        mine = [r for r in rows if r["parent_seed"] == seed and r["parent_step"] == step]
        screen = [
            r
            for r in mine
            if r["arm"] == "control" and r["data_order_seed"] <= 20272001 + 10 * i + 3
        ]
        ctrl = [r for r in mine if r["arm"] == "control" and r["data_order_seed"] >= 20275001]
        pulse = [r for r in mine if r["arm"] == "pulse"]
        sham = [r for r in mine if r["arm"] == "sham"]
        rec = {
            "parent_seed": seed,
            "parent_step": step,
            "index": i,
            "screen": (sum(r["event_at_endpoint"] for r in screen), len(screen)),
            "aborted": {
                a: sum(1 for r in mine if r["arm"] == a and r.get("aborted"))
                for a in ("control", "pulse", "sham")
            },
        }
        if not ctrl or not pulse:
            per_parent.append(rec)
            continue
        for name, arm in (("control", ctrl), ("pulse", pulse), ("sham", sham)):
            rec[name] = (sum(r["event_at_endpoint"] for r in arm), len(arm))
            rec[name + "_endpoint_scores"] = [round(r["endpoint_score_nats"], 4) for r in arm]
            rec[name + "_secondary_mean"] = {
                k: float(
                    np.mean([r["secondary_readouts_at_endpoint"][k]["score_nats"] for r in arm])
                )
                for k in READOUTS
                if all(k in r.get("secondary_readouts_at_endpoint", {}) for r in arm)
            }
            rec[name + "_training_loss_endpoint_mean"] = float(
                np.mean([r["trajectory"][-1]["training_loss"] for r in arm])
            )
        xc, nc = rec["control"]
        xp, np_ = rec["pulse"]
        rec["pulse_minus_control"] = newcombe(xp, np_, xc, nc)
        rec["fisher_pulse_control_p"] = fisher_exact([[xp, np_ - xp], [xc, nc - xc]])[1]
        if sham:
            xs, ns = rec["sham"]
            rec["pulse_minus_sham"] = newcombe(xp, np_, xs, ns)
            rec["fisher_pulse_sham_p"] = fisher_exact([[xp, np_ - xp], [xs, ns - xs]])[1]
        per_parent.append(rec)
    treated = [r for r in per_parent if "pulse_minus_control" in r]
    summary = {"n_parents_treated": len(treated)}
    for key in ("pulse_minus_control", "pulse_minus_sham"):
        diffs = [r[key][0] for r in treated if key in r]
        if not diffs:
            continue
        pos = sum(d > 0 for d in diffs)
        neg = sum(d < 0 for d in diffs)
        sign_p = (
            binomtest(pos, pos + neg, 0.5, alternative="greater").pvalue
            if pos + neg
            else float("nan")
        )
        rng = np.random.default_rng(0)
        arr = np.array(diffs)
        boots = [rng.choice(arr, len(arr), replace=True).mean() for _ in range(10000)]
        summary[key] = {
            "parent_diffs": diffs,
            "mean": float(arr.mean()),
            "bootstrap_95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "sign_test_pos_neg_ties": [pos, neg, len(diffs) - pos - neg],
            "sign_test_one_sided_p": sign_p,
        }
    for r in per_parent:
        line = (
            f"seed{r['parent_seed']}@{r['parent_step']}: screen {r['screen'][0]}/{r['screen'][1]}"
        )
        if "pulse" in r:
            line += f" | control {r['control'][0]}/{r['control'][1]} pulse {r['pulse'][0]}/{r['pulse'][1]}"
            if "sham" in r:
                line += f" sham {r['sham'][0]}/{r['sham'][1]}"
            d, lo, hi = r["pulse_minus_control"]
            line += f" | pulse-control {d:+.2f} [{lo:+.2f},{hi:+.2f}] Fisher p={r['fisher_pulse_control_p']:.3f}"
            if "pulse_minus_sham" in r:
                d, lo, hi = r["pulse_minus_sham"]
                line += (
                    f" | pulse-sham {d:+.2f} [{lo:+.2f},{hi:+.2f}] p={r['fisher_pulse_sham_p']:.3f}"
                )
        print(line)
    print(json.dumps(summary, indent=1))
    if result_path:
        json.dump(
            {"per_parent": per_parent, "summary": summary, "n_branches": len(rows)},
            open(result_path, "w"),
            indent=1,
        )


if __name__ == "__main__":
    main()
