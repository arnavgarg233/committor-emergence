"""Monte Carlo estimator of the finite-horizon committor."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

from .stats import jeffreys_interval

BranchResult = bool | Mapping[str, Any]
Branch = Callable[[int, int, str], BranchResult]


@dataclass(frozen=True)
class CommittorEstimate:
    """A reproducible binomial estimate from independent continuation seeds."""

    successes: int
    branches: int
    probability: float
    interval_95: tuple[float, float]
    seeds: tuple[int, ...]
    horizon: int
    protocol: str
    outcomes: tuple[bool, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable record (also as k, B and q_hat)."""
        payload = asdict(self)
        payload.update({"k": self.successes, "B": self.branches, "q_hat": self.probability})
        return payload


def _acquired(result: BranchResult) -> bool:
    if isinstance(result, bool):
        return result
    if not isinstance(result, Mapping):
        raise TypeError("a branch must return bool or a mapping")
    keys = [key for key in ("acquired", "grokked", "event") if key in result]
    if len(keys) != 1 or type(result[keys[0]]) is not bool:
        raise ValueError("a branch mapping must contain exactly one boolean outcome field")
    return result[keys[0]]


def estimate_committor(
    branch: Branch,
    seeds: Iterable[int],
    *,
    horizon: int,
    protocol: str,
) -> CommittorEstimate:
    """Run one continuation per declared seed and estimate acquisition probability."""
    seed_tuple = tuple(seeds)
    if not seed_tuple:
        raise ValueError("at least one branch seed is required")
    if any(type(seed) is not int or seed < 0 for seed in seed_tuple):
        raise ValueError("branch seeds must be nonnegative integers")
    if len(set(seed_tuple)) != len(seed_tuple):
        raise ValueError("branch seeds must be unique")
    if type(horizon) is not int or horizon <= 0:
        raise ValueError("horizon must be a positive integer")
    if not protocol or not protocol.strip():
        raise ValueError("protocol must be a nonempty string")

    outcomes = tuple(_acquired(branch(seed, horizon, protocol)) for seed in seed_tuple)
    successes = sum(outcomes)
    branches = len(outcomes)
    return CommittorEstimate(
        successes=successes,
        branches=branches,
        probability=successes / branches,  # eq. (2): q = k / B
        interval_95=jeffreys_interval(successes, branches),
        seeds=seed_tuple,
        horizon=horizon,
        protocol=protocol,
        outcomes=outcomes,
    )
