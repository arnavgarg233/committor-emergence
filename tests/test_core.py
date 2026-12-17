"""Unit tests for the estimator, metrics, models, tasks and event detector."""

from __future__ import annotations

import math

import pytest
import torch

from committor_emergence import brier_score, estimate_committor, roc_auc
from committor_emergence.config import with_overrides
from committor_emergence.model import OneLayerTransformer, TwoLayerMLP
from committor_emergence.task import build_dataset
from committor_emergence.train import EventDetector


def test_branch_estimator_is_protocol_explicit_and_deterministic() -> None:
    calls = []

    def branch(seed: int, horizon: int, protocol: str) -> dict[str, bool]:
        calls.append((seed, horizon, protocol))
        return {"acquired": seed % 3 == 0}

    estimate = estimate_committor(branch, range(12, 20), horizon=500, protocol="reset")
    assert estimate.successes == 3
    assert estimate.branches == 8
    assert estimate.probability == 3 / 8
    assert estimate.seeds == tuple(range(12, 20))
    assert estimate.outcomes == (True, False, False, True, False, False, True, False)
    assert calls == [(seed, 500, "reset") for seed in range(12, 20)]
    assert estimate.interval_95[0] < estimate.probability < estimate.interval_95[1]
    assert estimate.to_dict()["q_hat"] == 3 / 8


def test_branch_estimator_rejects_partial_or_ambiguous_inputs() -> None:
    with pytest.raises(ValueError, match="unique"):
        estimate_committor(lambda *_: False, [1, 1], horizon=2, protocol="carry")
    with pytest.raises(ValueError, match="positive"):
        estimate_committor(lambda *_: False, [1], horizon=0, protocol="carry")
    with pytest.raises(ValueError, match="exactly one"):
        estimate_committor(
            lambda *_: {"acquired": True, "event": True},
            [1],
            horizon=2,
            protocol="carry",
        )


def test_predictive_metrics_handle_ties_and_validate_domains() -> None:
    assert roc_auc([0.9, 0.1, 0.5, 0.5], [1, 0, 1, 0]) == 0.875
    assert brier_score([0.75, 0.25], [1, 0]) == 0.0625
    with pytest.raises(ValueError, match="both outcome classes"):
        roc_auc([0.1, 0.2], [0, 0])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        brier_score([1.2], [1])


def _tiny_config(arch: str):
    return with_overrides(
        task="modadd",
        arch=arch,
        p=7,
        train_frac=0.4,
        d_model=8,
        n_heads=2,
        d_mlp=16,
        batch_size=8,
        device="cpu",
    )


def test_remote_transformer_and_mlp_logic_remain_reusable() -> None:
    for arch, model_type in (("transformer", OneLayerTransformer), ("mlp2", TwoLayerMLP)):
        config = _tiny_config(arch)
        train_x, train_y, test_x, test_y = build_dataset(config)
        torch.manual_seed(11)
        model = model_type(config)
        first = model(train_x[:5])
        second = model(train_x[:5])
        assert first.shape == (5, config.p)
        assert torch.equal(first, second)
        assert len(train_x) + len(test_x) == config.p**2
        assert len(train_y) + len(test_y) == config.p**2
        assert torch.isfinite(first).all()


def test_persistent_event_detector_fires_at_window_start() -> None:
    config = with_overrides(persist_evals=3, train_acc_thresh=0.9, test_acc_thresh=0.8)
    detector = EventDetector(config)
    detector.update(100, 0.95, 0.85)
    detector.update(200, 0.96, 0.86)
    assert detector.fired_at is None
    detector.update(300, 0.97, 0.87)
    assert detector.fired_at == 100
    detector.update(400, 0.0, 0.0)
    assert detector.fired_at == 100


def test_jeffreys_interval_endpoints_are_finite() -> None:
    low = estimate_committor(lambda *_: False, [1, 2, 3], horizon=1, protocol="reset")
    high = estimate_committor(lambda *_: True, [4, 5, 6], horizon=1, protocol="reset")
    assert low.interval_95[0] == 0.0
    assert high.interval_95[1] == 1.0
    assert all(math.isfinite(value) for value in (*low.interval_95, *high.interval_95))


def test_single_installable_package_exposes_the_estimator() -> None:
    import committor_emergence as package

    assert callable(package.estimate_committor)
    assert callable(package.finite_horizon_committor)
    assert callable(package.roc_auc)
    assert package.__version__


def test_icl_panel_config_reproduces_the_recorded_hashes() -> None:
    import json
    from pathlib import Path

    from committor_emergence.icl_config import ICLConfig

    payload = json.loads(
        (Path(__file__).resolve().parents[1] / "configs/icl_panel.json").read_text()
    )
    payload["betas"] = tuple(payload["betas"])
    assert ICLConfig(**payload).validate().hash() == "eda2cd564908"
    payload["device"] = "cpu"
    assert ICLConfig(**payload).validate().hash() == "035fe1266b0f"
