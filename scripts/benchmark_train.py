"""Fine-tuning one classifier for the benchmark."""


def best_epoch(f1_by_epoch):
    """The epoch (counting from 1) with the highest validation F1; a tie goes to the earlier epoch and an epoch
    whose F1 is None is skipped. Only validation numbers go in, so the test split cannot influence it."""
    scored = [(f1, -epoch) for epoch, f1 in enumerate(f1_by_epoch, start=1) if f1 is not None]
    if not scored:
        raise ValueError("no epoch has a defined validation F1")
    return -max(scored)[1]


def should_stop(f1_by_epoch, patience):
    """True when the best epoch so far is `patience` or more epochs behind the last one: early stopping on validation."""
    if patience < 1:
        raise ValueError("patience must be at least 1")
    return len(f1_by_epoch) - best_epoch(f1_by_epoch) >= patience
