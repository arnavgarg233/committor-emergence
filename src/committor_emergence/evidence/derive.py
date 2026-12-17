"""Shared numeric helpers and the table of named analyses."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path

Derivation = Callable[[Path, dict], dict]

_DERIVATIONS: dict[str, Derivation] = {}


def register(name: str, function: Derivation) -> None:
    if name in _DERIVATIONS and _DERIVATIONS[name] is not function:
        raise ValueError(f"derivation already registered: {name}")
    _DERIVATIONS[name] = function


def get(name: str) -> Derivation:
    if name not in _DERIVATIONS:
        raise KeyError(f"unknown derivation: {name}")
    return _DERIVATIONS[name]


def names() -> list[str]:
    return sorted(_DERIVATIONS)


# numeric primitives


def auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Tie-corrected ROC AUC via the rank-sum identity."""
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have equal length")
    positives = sum(1 for label in labels if label)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("AUC is undefined without both classes present")
    order = sorted(range(len(scores)), key=lambda index: scores[index])
    ranks = [0.0] * len(scores)
    position = 0
    while position < len(order):
        end = position
        while end + 1 < len(order) and scores[order[end + 1]] == scores[order[position]]:
            end += 1
        average = (position + end) / 2.0 + 1.0
        for index in range(position, end + 1):
            ranks[order[index]] = average
        position = end + 1
    positive_rank_sum = sum(rank for rank, label in zip(ranks, labels, strict=True) if label)
    return (positive_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def brier(forecasts: Sequence[float], labels: Sequence[int]) -> float:
    if len(forecasts) != len(labels):
        raise ValueError("forecasts and labels must have equal length")
    return sum(
        (forecast - label) ** 2 for forecast, label in zip(forecasts, labels, strict=True)
    ) / len(labels)


def spearman(first: Sequence[float], second: Sequence[float]) -> float:
    return pearson(_rank(first), _rank(second))


def pearson(first: Sequence[float], second: Sequence[float]) -> float:
    n = len(first)
    mean_first = sum(first) / n
    mean_second = sum(second) / n
    covariance = sum(
        (a - mean_first) * (b - mean_second) for a, b in zip(first, second, strict=True)
    )
    variance_first = sum((a - mean_first) ** 2 for a in first)
    variance_second = sum((b - mean_second) ** 2 for b in second)
    return covariance / math.sqrt(variance_first * variance_second)


def r_squared(observed: Sequence[float], predicted: Sequence[float]) -> float:
    mean_observed = sum(observed) / len(observed)
    residual = sum((o - p) ** 2 for o, p in zip(observed, predicted, strict=True))
    total = sum((o - mean_observed) ** 2 for o in observed)
    return 1.0 - residual / total


def _rank(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    position = 0
    while position < len(order):
        end = position
        while end + 1 < len(order) and values[order[end + 1]] == values[order[position]]:
            end += 1
        average = (position + end) / 2.0 + 1.0
        for index in range(position, end + 1):
            ranks[order[index]] = average
        position = end + 1
    return ranks


def fisher_exact_2x2(
    table: tuple[tuple[int, int], tuple[int, int]], alternative: str = "greater"
) -> float:
    """Exact Fisher probability for a 2x2 table without SciPy."""
    (a, b), (c, d) = table
    row1, row2 = a + b, c + d
    col1 = a + c
    total = row1 + row2

    def probability(value: int) -> float:
        return math.comb(row1, value) * math.comb(row2, col1 - value) / math.comb(total, col1)

    low = max(0, col1 - row2)
    high = min(row1, col1)
    if alternative == "greater":
        return sum(probability(value) for value in range(a, high + 1))
    if alternative == "less":
        return sum(probability(value) for value in range(low, a + 1))
    if alternative == "two-sided":
        observed = probability(a)
        return sum(
            probability(value)
            for value in range(low, high + 1)
            if probability(value) <= observed * (1 + 1e-12)
        )
    raise ValueError(f"unknown alternative: {alternative}")


def doubled_u(scores: Sequence[float], labels: Sequence[int]) -> int:
    """Twice the Mann-Whitney U: 2 per positive above a negative, 1 per tie."""
    positives = [s for s, y in zip(scores, labels, strict=True) if y]
    negatives = [s for s, y in zip(scores, labels, strict=True) if not y]
    return sum(2 if p > n else 1 if p == n else 0 for p in positives for n in negatives)


def exact_u_counts(scores: Sequence[float], positives: int) -> dict[int, int]:
    """Number of label assignments with each doubled U, over all C(n, k) choices.

    Tied scores are handled by choosing how many positives fall in each tie block.
    """
    blocks = sorted(Counter(scores).items())
    states = {(0, 0): 1}
    seen = 0
    for _value, size in blocks:
        updated: Counter = Counter()
        for (chosen, u), ways in states.items():
            for j in range(min(size, positives - chosen) + 1):
                below = seen - chosen
                key = (chosen + j, u + 2 * j * below + j * (size - j))
                updated[key] += ways * math.comb(size, j)
        states = updated
        seen += size
    return {u: ways for (chosen, u), ways in states.items() if chosen == positives}


def convolve_counts(first: dict[int, int], second: dict[int, int]) -> dict[int, int]:
    out: Counter = Counter()
    for a, ways_a in first.items():
        for b, ways_b in second.items():
            out[a + b] += ways_a * ways_b
    return dict(out)


def jeffreys_interval(k: int, n: int) -> tuple[float, float]:
    """Jeffreys 95 percent credible interval for a binomial proportion."""
    from scipy.stats import beta  # local import keeps the primitives importable

    lower = 0.0 if k == 0 else float(beta.ppf(0.025, k + 0.5, n - k + 0.5))
    upper = 1.0 if k == n else float(beta.ppf(0.975, k + 0.5, n - k + 0.5))
    return lower, upper


# artifact access helpers


def load_json(root: Path, relative: str) -> dict:
    return json.loads((root / relative).read_text())


def load_rows(root: Path, relative: str) -> list[dict[str, str]]:
    with (root / relative).open(newline="") as handle:
        lines = [line for line in handle if not line.startswith("#")]
    return list(csv.DictReader(lines))


def pointer(payload, path: str):
    """Resolve a slash-delimited JSON pointer such as `/per_system/modadd/auc`."""
    current = payload
    for token in path.strip("/").split("/"):
        if token == "":
            continue
        if isinstance(current, list):
            current = current[int(token)]
        else:
            current = current[token]
    return current


# generic derivations


def json_fields(root: Path, claim: dict) -> dict:
    """Extract named JSON pointers from the claim's first artifact."""
    payload = load_json(root, claim["artifacts"][0].split(":")[-1])
    return {field: pointer(payload, path) for field, path in claim.get("selectors", {}).items()}


def json_fields_multi(root: Path, claim: dict) -> dict:
    """Extract pointers of the form `<artifact index>:<pointer>`."""
    payloads = [load_json(root, name) for name in claim["artifacts"]]
    values = {}
    for field, path in claim.get("selectors", {}).items():
        index_text, _, rest = path.partition(":")
        values[field] = pointer(payloads[int(index_text)], rest)
    return values


register("json_fields", json_fields)
register("json_fields_multi", json_fields_multi)
