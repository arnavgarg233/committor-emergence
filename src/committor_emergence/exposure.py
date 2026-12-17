"""Deterministic training-example horizon arithmetic."""


def steps_for_examples(train_examples: int, batch_size: int, examples_seen: int) -> int:
    """Return updates needed to draw exactly ``examples_seen`` examples."""
    if train_examples <= 0:
        raise ValueError("train_examples must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if examples_seen < 0:
        raise ValueError("examples_seen must be nonnegative")
    if examples_seen == 0:
        return 0

    full_epochs, remainder = divmod(examples_seen, train_examples)
    updates_per_epoch = (train_examples + batch_size - 1) // batch_size
    residual_updates = (remainder + batch_size - 1) // batch_size if remainder else 0
    return full_epochs * updates_per_epoch + residual_updates
