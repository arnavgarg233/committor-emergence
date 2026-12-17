"""Small deterministic NumPy helpers for discrete Markov-state models."""

import numpy as np


def standardize(x):
    """Z-score columns of a two-dimensional feature matrix."""
    x = _matrix(x, "x")
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    return (x - mean) / scale, mean, scale


def assign(x, centers):
    """Assign each row of ``x`` to its closest center (first center breaks ties)."""
    x = _matrix(x, "x")
    centers = _matrix(centers, "centers")
    if x.shape[1] != centers.shape[1] or len(centers) == 0:
        raise ValueError("x and nonempty centers must have the same width")
    distance2 = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    return distance2.argmin(axis=1).astype(np.int64, copy=False)


def kmeans(x, k, seed=0, max_iter=100):
    """Deterministic k-means++ returning ``(centers, labels)``."""
    x = _matrix(x, "x")
    n, width = x.shape
    if not 1 <= int(k) <= n:
        raise ValueError("k must be between one and the number of rows")
    if max_iter < 1:
        raise ValueError("max_iter must be positive")
    k = int(k)
    rng = np.random.default_rng(seed)
    centers = np.empty((k, width), dtype=np.float64)
    chosen = np.zeros(n, dtype=bool)
    first = int(rng.integers(n))
    centers[0], chosen[first] = x[first], True
    nearest2 = ((x - centers[0]) ** 2).sum(axis=1)
    for j in range(1, k):
        total = float(nearest2.sum())
        if total == 0.0:
            point = int(np.flatnonzero(~chosen)[0])
        else:
            point = int(np.searchsorted(np.cumsum(nearest2), rng.random() * total, side="right"))
            point = min(point, n - 1)
        centers[j], chosen[point] = x[point], True
        nearest2 = np.minimum(nearest2, ((x - centers[j]) ** 2).sum(axis=1))

    for _ in range(max_iter):
        labels = assign(x, centers)
        updated = centers.copy()
        for j in range(k):
            members = x[labels == j]
            if len(members):
                updated[j] = members.mean(axis=0)
            else:
                updated[j] = x[int(nearest2.argmax())]
        if np.array_equal(updated, centers):
            break
        centers = updated
        nearest2 = ((x - centers[labels]) ** 2).sum(axis=1)
    return centers, assign(x, centers)


def count_matrix(traj_labels, lag, n_states=None):
    """Estimate a row-stochastic transition matrix from labelled trajectories."""
    if int(lag) != lag or lag < 1:
        raise ValueError("lag must be a positive integer")
    lag = int(lag)
    trajectories = _trajectories(traj_labels)
    observed = [a for a in trajectories if len(a)]
    inferred = max((int(a.max()) for a in observed), default=-1) + 1
    n_states = inferred if n_states is None else int(n_states)
    if n_states < inferred or n_states < 1:
        raise ValueError("n_states must cover at least one nonnegative label")
    counts = np.zeros((n_states, n_states), dtype=np.float64)
    for labels in trajectories:
        if len(labels) > lag:
            np.add.at(counts, (labels[:-lag], labels[lag:]), 1.0)
    row_sum = counts.sum(axis=1)
    transition = np.divide(
        counts, row_sum[:, None], out=np.zeros_like(counts), where=row_sum[:, None] != 0.0
    )
    transition[row_sum == 0.0, row_sum == 0.0] = 1.0
    return transition


def absorption_committor(T, grok_idx, doom_idx):
    """Return probability of reaching ``grok_idx`` before ``doom_idx``."""
    T = _transition(T)
    grok = _indices(grok_idx, len(T), "grok_idx")
    doom = _indices(doom_idx, len(T), "doom_idx")
    if np.intersect1d(grok, doom).size:
        raise ValueError("grok_idx and doom_idx must be disjoint")
    unknown = np.setdiff1d(np.arange(len(T)), np.r_[grok, doom], assume_unique=False)
    q = np.zeros(len(T), dtype=np.float64)
    q[grok] = 1.0
    if len(unknown):
        A = np.eye(len(unknown)) - T[np.ix_(unknown, unknown)]
        b = T[np.ix_(unknown, grok)].sum(axis=1)
        try:
            q[unknown] = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            q[unknown] = np.linalg.lstsq(A, b, rcond=None)[0]
    return np.clip(q, 0.0, 1.0)


def qsd(T_UU):
    """Return the normalized left Perron eigenvector of a transient operator."""
    T_UU = _transition(T_UU, stochastic=False)
    values, vectors = np.linalg.eig(T_UU.T)
    vector = np.real(vectors[:, int(np.argmax(np.real(values)))])
    if vector.sum() < 0.0:
        vector = -vector
    vector = np.maximum(vector, 0.0)
    if vector.sum() == 0.0:
        vector = np.abs(np.real(vectors[:, int(np.argmax(np.real(values)))]))
    return vector / vector.sum()


def implied_timescales(T, lags):
    """Return nonstationary implied timescales for each supplied lag."""
    lag_values = list(lags) if np.ndim(lags) else [lags]
    if isinstance(T, dict):
        pairs = [(lag, T[lag]) for lag in lag_values]
    elif np.asarray(T).ndim == 3:
        pairs = list(zip(lag_values, np.asarray(T)))
    else:
        pairs = [(lag, T) for lag in lag_values]
    out = {}
    for lag, operator in pairs:
        eig = np.linalg.eigvals(_transition(operator))
        magnitudes = np.sort(np.abs(eig))[::-1]
        values = []
        for value in magnitudes[1:]:
            values.append(
                np.inf
                if np.isclose(value, 1.0)
                else (0.0 if value == 0.0 else -float(lag) / np.log(value))
            )
        out[int(lag)] = np.asarray(values)
    return out


def ck_test(T):
    """Chapman--Kolmogorov two-lag prediction, ``T(lag)^2``."""
    T = _transition(T)
    return T @ T


def finite_horizon_committor(T, grok_idx, doom_idx, horizon):
    """Finite-horizon committor ``q_H(i) = P(grok before doom within H steps)``."""
    T = _transition(T)
    n = len(T)
    grok = _indices(grok_idx, n, "grok_idx")
    doom = _indices(doom_idx, n, "doom_idx")
    if np.intersect1d(grok, doom).size:
        raise ValueError("grok_idx and doom_idx must be disjoint")
    if int(horizon) != horizon or horizon < 0:
        raise ValueError("horizon must be a nonnegative integer")
    interior = np.setdiff1d(np.arange(n), np.r_[grok, doom], assume_unique=False)
    q = np.zeros(n, dtype=np.float64)
    q[grok] = 1.0
    for _ in range(int(horizon)):
        stepped = T @ q
        nxt = np.zeros(n, dtype=np.float64)
        nxt[grok] = 1.0
        nxt[interior] = stepped[interior]
        q = nxt
    return np.clip(q, 0.0, 1.0)


def _label_sequences(traj_labels, n_states):
    sequences = _trajectories(traj_labels)
    inferred = max((int(a.max()) for a in sequences if len(a)), default=-1) + 1
    if n_states is None:
        n_states = inferred
    n_states = int(n_states)
    if n_states < inferred or n_states < 1:
        raise ValueError("n_states must cover every observed label")
    return sequences, n_states


def _fate_array(fates, n_traj):
    fates = np.asarray(fates)
    if fates.shape != (n_traj,):
        raise ValueError("fates must supply one terminal outcome per trajectory")
    fates = fates.astype(np.float64, copy=False)
    if not np.isin(fates, (0.0, 1.0)).all():
        raise ValueError("fates must be 0 (doom) or 1 (grok)")
    return fates


def fate_overlap(traj_labels, fates, grok_idx, doom_idx, n_states=None):
    """Null test: do eventual-grok and eventual-doom trajectories share states?"""
    sequences, n_states = _label_sequences(traj_labels, n_states)
    fates = _fate_array(fates, len(sequences))
    grok = set(int(i) for i in _indices(grok_idx, n_states, "grok_idx"))
    doom = set(int(i) for i in _indices(doom_idx, n_states, "doom_idx"))
    absorbing = grok | doom
    counts = np.zeros((n_states, 2), dtype=np.int64)
    for labels, fate in zip(sequences, fates):
        bucket = int(fate)
        for label in labels:
            label = int(label)
            if label in absorbing:
                continue
            counts[label, bucket] += 1
    total = int(counts.sum())
    grok_visits = counts[:, 1]
    doom_visits = counts[:, 0]
    mixed = (grok_visits > 0) & (doom_visits > 0)
    mixed_visits = int(counts[mixed].sum())
    per_state = counts.sum(axis=1)
    minority = np.minimum(grok_visits, doom_visits)
    return {
        "grok_visits": grok_visits,
        "doom_visits": doom_visits,
        "mixed_states": np.flatnonzero(mixed),
        "n_interior_visits": total,
        "n_mixed_visits": mixed_visits,
        "overlap": (mixed_visits / total) if total else 0.0,
        "minority_fraction": (int(minority.sum()) / total) if total else 0.0,
        "per_state_visits": per_state,
    }


def mc_committor(traj_labels, fates, grok_idx, doom_idx, n_states=None):
    """Monte-Carlo committor ``q_MC(l)`` from empirical fate frequencies."""
    sequences, n_states = _label_sequences(traj_labels, n_states)
    fates = _fate_array(fates, len(sequences))
    grok = set(int(i) for i in _indices(grok_idx, n_states, "grok_idx"))
    doom = set(int(i) for i in _indices(doom_idx, n_states, "doom_idx"))
    absorbing = grok | doom
    grok_sum = np.zeros(n_states, dtype=np.float64)
    visits = np.zeros(n_states, dtype=np.float64)
    for labels, fate in zip(sequences, fates):
        for label in labels:
            label = int(label)
            if label in absorbing:
                continue
            grok_sum[label] += fate
            visits[label] += 1.0
    q = np.full(n_states, np.nan, dtype=np.float64)
    seen = visits > 0
    q[seen] = grok_sum[seen] / visits[seen]
    q[list(grok)] = 1.0
    q[list(doom)] = 0.0
    return q, visits


def coarse_martingale_defect(T, q, grok_idx, doom_idx):
    """Harmonicity residual ``(T q - q)`` on interior states (self-consistency)."""
    T = _transition(T)
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (len(T),):
        raise ValueError("q must have one entry per state")
    grok = _indices(grok_idx, len(T), "grok_idx")
    doom = _indices(doom_idx, len(T), "doom_idx")
    interior = np.setdiff1d(np.arange(len(T)), np.r_[grok, doom], assume_unique=False)
    resid = T @ q - q
    interior_resid = resid[interior]
    return {
        "residual": resid,
        "interior_states": interior,
        "max_abs_interior": (float(np.abs(interior_resid).max()) if len(interior) else 0.0),
        "rms_interior": (float(np.sqrt(np.mean(interior_resid**2))) if len(interior) else 0.0),
    }


def empirical_martingale_defect(
    q, traj_labels, fates, grok_idx, doom_idx, n_states=None, seed=0, n_boot=2000, n_perm=None
):
    """True-dynamics martingale defect of committor field ``q`` on trajectories."""
    if n_perm is None:
        n_perm = n_boot
    sequences, n_states = _label_sequences(traj_labels, n_states)
    fates = _fate_array(fates, len(sequences))
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (n_states,):
        raise ValueError("q must have one entry per state")
    grok = set(int(i) for i in _indices(grok_idx, n_states, "grok_idx"))
    doom = set(int(i) for i in _indices(doom_idx, n_states, "doom_idx"))
    absorbing = grok | doom

    n_traj = len(sequences)
    # Per-trajectory per-state residual sums / counts -> vectorized bootstrap.
    traj_resid = np.zeros((n_traj, n_states), dtype=np.float64)
    traj_count = np.zeros((n_traj, n_states), dtype=np.float64)
    for t, (labels, fate) in enumerate(zip(sequences, fates)):
        for label in labels:
            label = int(label)
            if label in absorbing or not np.isfinite(q[label]):
                continue
            traj_resid[t, label] += fate - q[label]
            traj_count[t, label] += 1.0
    total = float(traj_count.sum())
    if total == 0.0:
        raise ValueError("no interior visits to evaluate the defect")

    def _stats(resid_mat, count_mat):
        state_resid = resid_mat.sum(axis=0)
        state_count = count_mat.sum(axis=0)
        tot = state_count.sum()
        signed = state_resid.sum() / tot
        seen = state_count > 0
        per = np.zeros(n_states, dtype=np.float64)
        per[seen] = state_resid[seen] / state_count[seen]
        wrms = np.sqrt((state_count * per**2).sum() / tot)
        return signed, wrms, per, state_count

    signed, wrms, per_state, state_count = _stats(traj_resid, traj_count)
    per_state_field = np.full(n_states, np.nan, dtype=np.float64)
    seen = state_count > 0
    per_state_field[seen] = per_state[seen]

    rng = np.random.default_rng(seed)
    boot_signed = np.empty(int(n_boot), dtype=np.float64)
    boot_rms = np.empty(int(n_boot), dtype=np.float64)
    for b in range(int(n_boot)):
        pick = rng.integers(0, n_traj, size=n_traj)
        s, w, _, _ = _stats(traj_resid[pick], traj_count[pick])
        boot_signed[b] = s
        boot_rms[b] = w
    ok = np.isfinite(boot_signed)
    boot_signed, boot_rms = boot_signed[ok], boot_rms[ok]
    if len(boot_signed):
        s_lo, s_hi = float(np.percentile(boot_signed, 2.5)), float(np.percentile(boot_signed, 97.5))
        r_lo, r_hi = float(np.percentile(boot_rms, 2.5)), float(np.percentile(boot_rms, 97.5))
    else:
        s_lo = s_hi = r_lo = r_hi = float("nan")

    # null for weighted_rms: permute whole-trajectory fates, keep q fixed
    fate_vec = fates.astype(np.float64)
    perm_rng = np.random.default_rng(int(seed) + 1)
    n_perm = int(n_perm)
    if n_perm > 0 and seen.any():
        perm_fates = np.array(
            [perm_rng.permutation(fate_vec) for _ in range(n_perm)], dtype=np.float64
        )
        weighted_fate = perm_fates @ traj_count  # (n_perm, n_states)
        per_perm = np.zeros((n_perm, n_states), dtype=np.float64)
        sc = state_count[seen]
        per_perm[:, seen] = weighted_fate[:, seen] / sc - q[seen]
        null_rms = np.sqrt((state_count[None, :] * per_perm**2).sum(axis=1) / total)
        # ties-inclusive (>=) so a permutation-invariant field yields p ~ 1
        n_ge = int(np.sum(null_rms >= wrms - 1e-12))
        perm_p = float((1 + n_ge) / (1 + n_perm))
        null_rms_mean = float(null_rms.mean())
    else:
        perm_p = float("nan")
        null_rms_mean = float("nan")
    return {
        # signed mean: a martingale summary that CAN cancel across states
        "defect": float(signed),
        "se": float(np.std(boot_signed, ddof=1)) if len(boot_signed) > 1 else float("nan"),
        "ci95": [s_lo, s_hi],
        "signed_excludes_zero": bool(len(boot_signed) and (s_lo > 0.0 or s_hi < 0.0)),
        # visit-weighted RMS of the per-state field (0 iff lumpable); judged
        # against the permutation null because it has a positive noise floor
        "weighted_rms": float(wrms),
        "weighted_rms_ci95": [r_lo, r_hi],
        # calibrated lumpability falsifier: weighted_rms vs a fate-permutation
        # null (replaces the noise-floor rms_excludes_zero rule).
        "perm_p": perm_p,
        "null_rms_mean": null_rms_mean,
        "n_perm": n_perm,
        "rms_exceeds_null": bool(np.isfinite(perm_p) and perm_p < 0.05),
        "max_abs_per_state": float(np.nanmax(np.abs(per_state_field))) if seen.any() else 0.0,
        "n_visits": int(total),
        "n_traj": n_traj,
        "per_state_defect": per_state_field,
    }


def _auc(scores, labels):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    # average ties
    sorted_scores = scores[order]
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    rank_pos = ranks[labels == 1].sum()
    return float((rank_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def msm_committor_probe(
    traj_labels, fates, grok_idx, doom_idx, n_states=None, lag=1, seed=0, n_boot=2000
):
    """Non-circular ``q_MSM`` committor + martingale probe over microstates."""
    sequences, n_states = _label_sequences(traj_labels, n_states)
    fates = _fate_array(fates, len(sequences))
    T = count_matrix(sequences, lag=lag, n_states=n_states)
    q_msm = absorption_committor(T, grok_idx, doom_idx)
    q_mc, visits = mc_committor(sequences, fates, grok_idx, doom_idx, n_states)
    overlap = fate_overlap(sequences, fates, grok_idx, doom_idx, n_states)
    coarse = coarse_martingale_defect(T, q_msm, grok_idx, doom_idx)
    true_defect = empirical_martingale_defect(
        q_msm, sequences, fates, grok_idx, doom_idx, n_states, seed, n_boot
    )

    grok = set(int(i) for i in _indices(grok_idx, n_states, "grok_idx"))
    doom = set(int(i) for i in _indices(doom_idx, n_states, "doom_idx"))
    absorbing = grok | doom
    mixed = set(int(i) for i in overlap["mixed_states"])
    scores, outcomes = [], []
    for labels, fate in zip(sequences, fates):
        for label in labels:
            label = int(label)
            if label in absorbing or label not in mixed:
                continue
            scores.append(q_msm[label])
            outcomes.append(int(fate))
    auc = _auc(scores, outcomes) if scores else float("nan")

    return {
        "n_states": n_states,
        "n_trajectories": len(sequences),
        "lag": int(lag),
        "grok_idx": sorted(grok),
        "doom_idx": sorted(doom),
        "transition_matrix": T,
        "q_MSM": q_msm,
        "q_MC": q_mc,
        "visits": visits,
        "overlap": overlap,
        "coarse_defect": coarse,
        "true_defect": true_defect,
        "separation": {
            "auc_qMSM_vs_fate_on_mixed": auc,
            "n_mixed_visits_scored": len(scores),
        },
        "falsifiability": {
            "non_circular": (
                "q_MSM uses only the observable transition matrix "
                "and observable absorbing states; it never reads "
                "the training committor or per-trajectory fate"
            ),
            "coarse_defect_is_zero_by_construction": True,
            "true_defect_can_be_large": True,
            "large_when": (
                "the observable partition is non-lumpable: a slow "
                "hidden coordinate drives fate but is absent from the "
                "features (or lag < observable memory time), so q_MSM "
                "mislabels mixed microstates and E[fate - q_MSM] "
                "leaves the CI"
            ),
            "replication_when": (
                "true_defect CI covers 0 AND q_MSM separates "
                "fate on mixed microstates (AUC > 0.5): the "
                "observable MSM committor is the true committor"
            ),
        },
    }


def lump_microstates(features, k, seed=0, standardize_features=True):
    """Standardize (optionally) then k-means-lump features into microstates."""
    features = _matrix(features, "features")
    if standardize_features:
        z, mean, scale = standardize(features)
    else:
        z = features
        mean = np.zeros(features.shape[1])
        scale = np.ones(features.shape[1])
    centers, labels = kmeans(z, k, seed=seed)
    return labels, centers, mean, scale


def split_labels(labels, lengths):
    """Split a stacked label vector into per-trajectory sequences by length."""
    labels = np.asarray(labels, dtype=np.int64)
    lengths = [int(n) for n in lengths]
    if sum(lengths) != len(labels):
        raise ValueError("lengths must sum to the number of labels")
    out, start = [], 0
    for n in lengths:
        out.append(labels[start : start + n])
        start += n
    return out


def _matrix(x, name):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError(f"{name} must be a nonempty finite 2-D array")
    return x


def _trajectories(traj_labels):
    if isinstance(traj_labels, np.ndarray) and traj_labels.ndim == 1:
        traj_labels = [traj_labels]
    out = []
    for labels in traj_labels:
        labels = np.asarray(labels, dtype=np.int64)
        if labels.ndim != 1 or (len(labels) and labels.min() < 0):
            raise ValueError("trajectory labels must be one-dimensional nonnegative integers")
        out.append(labels)
    return out


def _indices(index, n, name):
    values = np.atleast_1d(index).astype(np.int64, copy=False)
    if not len(values) or values.min() < 0 or values.max() >= n:
        raise ValueError(f"{name} must be nonempty valid state indices")
    return np.unique(values)


def _transition(T, stochastic=True):
    T = np.asarray(T, dtype=np.float64)
    if T.ndim != 2 or T.shape[0] != T.shape[1] or not len(T) or np.any(T < 0.0):
        raise ValueError("transition operator must be a nonempty square nonnegative matrix")
    if stochastic and not np.allclose(T.sum(axis=1), 1.0, atol=1e-10, rtol=1e-10):
        raise ValueError("transition matrix must be row-stochastic")
    if not np.isfinite(T).all():
        raise ValueError("transition operator must be finite")
    return T
