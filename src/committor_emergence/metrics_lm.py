"""Held-out metrics for byte-level in-context learning."""

import torch
import torch.nn.functional as F


def _validate_window(window, ctx, name):
    if len(window) != 2:
        raise ValueError(f"{name} must be a (start, end) pair")
    start, end = int(window[0]), int(window[1])
    if not 0 <= start < end <= ctx:
        raise ValueError(f"{name}={window!r} must satisfy 0 <= start < end <= {ctx}")
    return start, end


def prefix_matching_score(logits: torch.Tensor, tokens: torch.Tensor) -> float:
    """Mean probability on the continuation of the latest matching prefix."""
    if logits.ndim != 3 or tokens.ndim != 2:
        raise ValueError("logits/tokens must have shapes (B,T,V) and (B,T)")
    if logits.shape[:2] != tokens.shape:
        raise ValueError("logits and tokens must share batch/time dimensions")
    probabilities = torch.softmax(logits, dim=-1)
    values = []
    rows = tokens.detach().cpu().tolist()
    for batch, row in enumerate(rows):
        latest = {}
        for time in range(1, len(row)):
            # only earlier, non-overlapping occurrences count
            previous = time - 2
            if previous >= 1:
                latest[(row[previous - 1], row[previous])] = row[previous + 1]
            continuation = latest.get((row[time - 1], row[time]))
            if continuation is not None:
                values.append(probabilities[batch, time, continuation])
    if not values:
        return 0.0
    return torch.stack(values).mean().item()


@torch.no_grad()
def evaluate_icl(
    model, heldout_x: torch.Tensor, heldout_y: torch.Tensor, early_window, late_window
) -> dict:
    """Held-out loss-difference and induction metrics."""
    if heldout_x.shape != heldout_y.shape or heldout_x.ndim != 2:
        raise ValueError("heldout_x and heldout_y must share shape (B,T)")
    ctx = heldout_x.shape[1]
    early_start, early_end = _validate_window(early_window, ctx, "icl_early_window")
    late_start, late_end = _validate_window(late_window, ctx, "icl_late_window")

    was_training = model.training
    model.eval()
    try:
        logits = model(heldout_x)
        losses = F.cross_entropy(logits.transpose(1, 2), heldout_y, reduction="none")
        early = losses[:, early_start:early_end].mean()
        late = losses[:, late_start:late_end].mean()
        return {
            "icl": (early - late).item(),
            "heldout_loss": losses.mean().item(),
            "early_loss": early.item(),
            "late_loss": late.item(),
            "prefix_match": prefix_matching_score(logits, heldout_x),
        }
    finally:
        model.train(was_training)
