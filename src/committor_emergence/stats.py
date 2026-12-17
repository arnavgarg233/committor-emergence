"""Intervals and tests used in the analysis."""

import math
import random

# ---------- Beta quantiles without scipy ----------


def _log_beta(a, b):
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def _betainc(a, b, x, iters=300, eps=1e-12):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_front = a * math.log(x) + b * math.log(1 - x) - _log_beta(a, b)
    front = math.exp(ln_front)
    if x < (a + 1) / (a + b + 2):
        return front * _betacf(a, b, x, iters, eps) / a
    return 1.0 - front * _betacf(b, a, 1 - x, iters, eps) / b


def _betacf(a, b, x, iters, eps):
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, iters + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def beta_ppf(q, a, b, tol=1e-10):
    """Quantile of Beta(a,b) by bisection on the regularized inc."""
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if _betainc(a, b, mid) < q:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return (lo + hi) / 2


def jeffreys_interval(k, B, level=0.95):
    """Equal-tailed Jeffreys interval for a binomial proportion."""
    a, b = k + 0.5, B - k + 0.5
    lo = 0.0 if k == 0 else beta_ppf((1 - level) / 2, a, b)
    hi = 1.0 if k == B else beta_ppf(1 - (1 - level) / 2, a, b)
    return lo, hi


def jeffreys_upper(k, B, level=0.95):
    """One-sided Jeffreys upper bound, used to certify q <= parent_q_max."""
    return 1.0 if k == B else beta_ppf(level, k + 0.5, B - k + 0.5)


# ---------- Pair-level synergy ----------


def synergy(q_a, q_b, q_child):
    return q_child - max(q_a, q_b)


def pair_bootstrap(pairs, n_boot=10_000, stat="mean", seed=0, resample="posterior"):
    """pairs: list of dicts with keys k_a,B_a,k_b,B_b,k_c,B_c."""
    rng = random.Random(seed)
    n = len(pairs)
    point = _pooled([_syn_from_counts(p) for p in pairs], stat)
    boots = []
    for _ in range(n_boot):
        sample = [pairs[rng.randrange(n)] for _ in range(n)]
        vals = []
        for p in sample:
            qa = _resample_q(rng, p["k_a"], p["B_a"], resample)
            qb = _resample_q(rng, p["k_b"], p["B_b"], resample)
            qc = _resample_q(rng, p["k_c"], p["B_c"], resample)
            vals.append(synergy(qa, qb, qc))
        boots.append(_pooled(vals, stat))
    boots.sort()
    return point, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def _syn_from_counts(p):
    return synergy(p["k_a"] / p["B_a"], p["k_b"] / p["B_b"], p["k_c"] / p["B_c"])


def _binom_resample(rng, k, B):
    ph = k / B
    return sum(rng.random() < ph for _ in range(B)) / B


def _beta_sample(rng, a, b):
    def gamma(shape):
        if shape < 1.0:
            return gamma(shape + 1.0) * rng.random() ** (1.0 / shape)
        d = shape - 1.0 / 3.0
        c = 1.0 / math.sqrt(9.0 * d)
        while True:
            x = rng.gauss(0.0, 1.0)
            v = (1.0 + c * x) ** 3
            if v <= 0:
                continue
            u = rng.random()
            if math.log(u) < 0.5 * x * x + d - d * v + d * math.log(v):
                return d * v

    ga, gb = gamma(a), gamma(b)
    return ga / (ga + gb)


def _resample_q(rng, k, B, mode):
    if mode == "posterior":
        ph = _beta_sample(rng, k + 0.5, B - k + 0.5)
    else:
        ph = k / B
    return sum(rng.random() < ph for _ in range(B)) / B


def _pooled(vals, stat):
    if stat == "mean":
        return sum(vals) / len(vals)
    s = sorted(vals)
    m = len(s) // 2
    return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2


# ---------- pass/fail checks ----------

NORM_CONTROL_KEYS = ("norm_global", "norm_layerwise")


def pair_synergy_check(pairs, control_q_by_pair=None):
    """Pass/fail of the pair-synergy checks."""
    syns = [_syn_from_counts(p) for p in pairs]
    best = max(syns) if syns else float("-inf")
    out = {"any_pair_delta_ge_0.30": best >= 0.30, "best_synergy": best}
    if control_q_by_pair:
        explained, other = [], []
        for p, s in zip(pairs, syns):
            ctrls = control_q_by_pair.get(p.get("pair_id"), {})
            if not ctrls or s <= 0:
                continue
            base = max(p["k_a"] / p["B_a"], p["k_b"] / p["B_b"])
            norm_qs = [v for k, v in ctrls.items() if k in NORM_CONTROL_KEYS]
            if norm_qs:
                explained.append(min(1.0, max(0.0, (max(norm_qs) - base) / s)))
            oth = {k: v for k, v in ctrls.items() if k not in NORM_CONTROL_KEYS}
            if oth:
                other.append(min(1.0, max(0.0, (max(oth.values()) - base) / s)))
        if explained:
            frac = sum(explained) / len(explained)
            out["norm_controls_explain_frac"] = frac
            out["norm_explains_ge_80pct"] = frac >= 0.80
        if other:
            out["other_controls_explain_frac"] = sum(other) / len(other)
    return out
