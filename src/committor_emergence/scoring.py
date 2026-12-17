"""ROC AUC and Brier score."""

from __future__ import annotations

from collections.abc import Sequence


def _paired(scores: Sequence[float], labels: Sequence[int]) -> tuple[list[float], list[int]]:
    values = [float(value) for value in scores]
    outcomes = list(labels)
    if not values or len(values) != len(outcomes):
        raise ValueError("scores and labels must be nonempty and have equal length")
    if any(type(label) is not int or label not in (0, 1) for label in outcomes):
        raise ValueError("labels must be integer zeros or ones")
    return values, outcomes


def roc_auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Tie-corrected area under the receiver-operating-characteristic curve."""
    values, outcomes = _paired(scores, labels)
    positives = sum(outcomes)
    negatives = len(outcomes) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("ROC AUC requires both outcome classes")

    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    position = 0
    while position < len(order):
        end = position
        while end + 1 < len(order) and values[order[end + 1]] == values[order[position]]:
            end += 1
        average_rank = (position + end) / 2.0 + 1.0
        for ordered_index in range(position, end + 1):
            ranks[order[ordered_index]] = average_rank
        position = end + 1
    positive_rank_sum = sum(rank for rank, label in zip(ranks, outcomes, strict=True) if label)
    return (positive_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def brier_score(forecasts: Sequence[float], labels: Sequence[int]) -> float:
    """Mean squared error of probabilistic binary forecasts."""
    values, outcomes = _paired(forecasts, labels)
    if any(value < 0.0 or value > 1.0 for value in values):
        raise ValueError("forecasts must lie in [0, 1]")
    return sum(
        (forecast - label) ** 2 for forecast, label in zip(values, outcomes, strict=True)
    ) / len(outcomes)
