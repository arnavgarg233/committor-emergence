"""Tests for the Markov-state-model committor helpers."""

import numpy as np

from committor_emergence import msm


# finite-horizon committor
def _birth_death(n):
    T = np.zeros((n + 1, n + 1))
    T[0, 0] = T[n, n] = 1.0
    for i in range(1, n):
        T[i, i - 1] = T[i, i + 1] = 0.5
    return T


def test_finite_horizon_matches_absorption_limit():
    T = _birth_death(8)
    q_inf = msm.absorption_committor(T, [8], [0])
    q_fin = msm.finite_horizon_committor(T, [8], [0], 4000)
    assert np.allclose(q_inf, q_fin, atol=1e-6)
    assert np.allclose(q_fin, np.arange(9) / 8, atol=1e-6)


def test_finite_horizon_tower_identity_and_bug():
    # q_H = T^delta q_{H-delta} exactly; T^delta q_H is biased
    T = _birth_death(6)
    H, delta = 40, 3
    qH = msm.finite_horizon_committor(T, [6], [0], H)
    qHmd = msm.finite_horizon_committor(T, [6], [0], H - delta)
    Td = np.linalg.matrix_power(T, delta)
    assert np.allclose(Td @ qHmd, qH, atol=1e-12)  # correct horizon
    assert not np.allclose(Td @ qH, qH, atol=1e-6)  # buggy horizon


def test_finite_horizon_is_monotone_in_horizon():
    T = _birth_death(6)
    q_short = msm.finite_horizon_committor(T, [6], [0], 2)
    q_long = msm.finite_horizon_committor(T, [6], [0], 200)
    assert np.all(q_long + 1e-12 >= q_short)  # more time -> more grok


# lumpable partition: defect near 0
def _simulate_birth_death(n, n_traj, seed, start=None):
    rng = np.random.default_rng(seed)
    trajs, fates = [], []
    for _ in range(n_traj):
        s = int(rng.integers(1, n)) if start is None else start
        seq = [s]
        while s not in (0, n):
            s = s - 1 if rng.random() < 0.5 else s + 1
            seq.append(s)
        trajs.append(np.asarray(seq, dtype=np.int64))
        fates.append(1 if s == n else 0)
    return trajs, np.asarray(fates)


def test_lumpable_partition_has_small_true_defect():
    n = 6
    trajs, fates = _simulate_birth_death(n, n_traj=4000, seed=7)
    out = msm.msm_committor_probe(
        trajs, fates, grok_idx=[n], doom_idx=[0], n_states=n + 1, lag=1, seed=1, n_boot=400
    )
    td = out["true_defect"]
    # q_MSM matches the empirical fate frequency in every microstate.
    assert td["weighted_rms"] < 0.06, td["weighted_rms"]
    assert td["max_abs_per_state"] < 0.12, td["max_abs_per_state"]
    assert td["ci95"][0] <= 0.0 <= td["ci95"][1]  # signed CI covers 0
    # coarse (MSM self-consistency) defect is ~0 by construction
    assert out["coarse_defect"]["max_abs_interior"] < 1e-9
    # q_MSM DOES separate fate on mixed microstates (observables suffice here)
    assert out["separation"]["auc_qMSM_vs_fate_on_mixed"] > 0.55
    # and the microstates ARE genuinely mixed (non-trivial null)
    assert out["overlap"]["overlap"] > 0.5


# non-lumpable (hidden-coordinate) partition -> LARGE, falsifiable defect
def _hidden_state_sequences(n_each):
    trajs, fates = [], []
    for _ in range(n_each):
        trajs.append(np.array([1, 2, 3], dtype=np.int64))
        fates.append(1)
    for _ in range(n_each):
        trajs.append(np.array([2, 1, 0], dtype=np.int64))
        fates.append(0)
    return trajs, np.asarray(fates)


def test_nonlumpable_partition_is_falsified():
    trajs, fates = _hidden_state_sequences(300)
    out = msm.msm_committor_probe(
        trajs, fates, grok_idx=[3], doom_idx=[0], n_states=4, lag=1, seed=2, n_boot=400
    )

    # null holds: every interior visit is in a mixed microstate
    assert out["overlap"]["overlap"] == 1.0

    # q_MSM (transition structure) disagrees with q_MC (fate frequency)
    q_msm, q_mc = out["q_MSM"], out["q_MC"]
    assert abs(q_msm[1] - 1.0 / 3.0) < 1e-9
    assert abs(q_msm[2] - 2.0 / 3.0) < 1e-9
    assert abs(q_mc[1] - 0.5) < 1e-9 and abs(q_mc[2] - 0.5) < 1e-9

    td = out["true_defect"]
    # weighted RMS of the defect field is 1/6
    assert abs(td["weighted_rms"] - 1.0 / 6.0) < 1e-6, td["weighted_rms"]
    assert abs(td["max_abs_per_state"] - 1.0 / 6.0) < 1e-6
    # every trajectory visits both interior states once, so permuting fates
    # leaves the field unchanged and the permutation null cannot detect it
    assert td["rms_exceeds_null"] is False
    assert td["perm_p"] > 0.5
    # the signed mean cancels
    assert abs(td["defect"]) < 1e-9
    # coarse defect is 0 because q_MSM is harmonic under its own operator
    assert out["coarse_defect"]["max_abs_interior"] < 1e-9
    # q_MSM cannot separate fate here
    assert abs(out["separation"]["auc_qMSM_vs_fate_on_mixed"] - 0.5) < 1e-9


# permutation null for the weighted RMS
def _unbalanced_nonlumpable_sequences(n_each):
    trajs, fates = [], []
    for _ in range(n_each):
        trajs.append(np.array([1, 1, 2, 3], dtype=np.int64))
        fates.append(1)
    for _ in range(n_each):
        trajs.append(np.array([2, 2, 1, 0], dtype=np.int64))
        fates.append(0)
    return trajs, np.asarray(fates)


def test_lumpable_partition_does_not_exceed_perm_null():
    # a lumpable birth-death chain must not be flagged
    for n_traj in (200, 1000, 4000):
        trajs, fates = _simulate_birth_death(6, n_traj=n_traj, seed=7)
        out = msm.msm_committor_probe(
            trajs, fates, grok_idx=[6], doom_idx=[0], n_states=7, lag=1, seed=1, n_boot=400
        )
        td = out["true_defect"]
        assert td["weighted_rms"] > 0.0  # noise floor is nonzero
        assert td["null_rms_mean"] > td["weighted_rms"]  # null dwarfs observed
        assert td["perm_p"] > 0.5, (n_traj, td["perm_p"])
        assert td["rms_exceeds_null"] is False, (n_traj, td["perm_p"])


def test_nonlumpable_unbalanced_marginals_exceeds_null():
    # A genuine non-lumpability with UNBALANCED per-state marginals: the
    # calibrated fate-permutation null fires (p < 0.05 -> rms_exceeds_null True).
    trajs, fates = _unbalanced_nonlumpable_sequences(300)
    out = msm.msm_committor_probe(
        trajs, fates, grok_idx=[3], doom_idx=[0], n_states=4, lag=1, seed=2, n_boot=400
    )
    q_msm, q_mc = out["q_MSM"], out["q_MC"]
    # q_MSM is anti-correlated with the true fate frequency q_MC
    assert abs(q_msm[1] - 1.0 / 3.0) < 1e-9 and abs(q_mc[1] - 2.0 / 3.0) < 1e-9
    assert abs(q_msm[2] - 2.0 / 3.0) < 1e-9 and abs(q_mc[2] - 1.0 / 3.0) < 1e-9
    td = out["true_defect"]
    assert abs(td["weighted_rms"] - 1.0 / 3.0) < 1e-6, td["weighted_rms"]
    assert td["null_rms_mean"] < td["weighted_rms"]  # observed is the outlier
    assert td["perm_p"] < 0.05, td["perm_p"]
    assert td["rms_exceeds_null"] is True


def test_perm_null_is_deterministic():
    trajs, fates = _unbalanced_nonlumpable_sequences(120)
    a = msm.msm_committor_probe(trajs, fates, [3], [0], n_states=4, lag=1, seed=4, n_boot=200)
    b = msm.msm_committor_probe(trajs, fates, [3], [0], n_states=4, lag=1, seed=4, n_boot=200)
    assert a["true_defect"]["perm_p"] == b["true_defect"]["perm_p"]
    assert a["true_defect"]["null_rms_mean"] == b["true_defect"]["null_rms_mean"]


# building blocks + determinism
def test_fate_overlap_and_mc_committor():
    trajs, fates = _hidden_state_sequences(10)
    ov = msm.fate_overlap(trajs, fates, grok_idx=[3], doom_idx=[0], n_states=4)
    assert set(ov["mixed_states"].tolist()) == {1, 2}
    assert ov["overlap"] == 1.0
    q_mc, visits = msm.mc_committor(trajs, fates, [3], [0], n_states=4)
    assert abs(q_mc[1] - 0.5) < 1e-12 and abs(q_mc[2] - 0.5) < 1e-12
    assert visits[1] == 20 and visits[2] == 20


def test_lump_microstates_and_split_roundtrip():
    x = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.2, 5.1], [0.0, 5.0], [0.1, 5.1]])
    labels, centers, _, _ = msm.lump_microstates(x, k=3, seed=1729)
    labels2, _, _, _ = msm.lump_microstates(x, k=3, seed=1729)
    assert np.array_equal(labels, labels2)  # deterministic
    assert centers.shape == (3, 2)
    parts = msm.split_labels(labels, [2, 2, 2])
    assert np.array_equal(np.concatenate(parts), labels)


def test_probe_is_deterministic():
    trajs, fates = _simulate_birth_death(6, n_traj=200, seed=11)
    a = msm.msm_committor_probe(trajs, fates, [6], [0], n_states=7, lag=1, seed=3, n_boot=200)
    b = msm.msm_committor_probe(trajs, fates, [6], [0], n_states=7, lag=1, seed=3, n_boot=200)
    assert np.allclose(a["q_MSM"], b["q_MSM"], atol=0.0, equal_nan=True)
    assert a["true_defect"]["weighted_rms"] == b["true_defect"]["weighted_rms"]
    assert a["true_defect"]["ci95"] == b["true_defect"]["ci95"]


def test_auc_helper():
    assert abs(msm._auc([0.9, 0.1, 0.8, 0.2], [1, 0, 1, 0]) - 1.0) < 1e-12
    assert abs(msm._auc([0.5, 0.5], [1, 0]) - 0.5) < 1e-12


def main():
    tests = [
        obj for name, obj in sorted(globals().items()) if name.startswith("test_") and callable(obj)
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"\nAll {len(tests)} msm-committor tests passed.")


if __name__ == "__main__":
    main()
