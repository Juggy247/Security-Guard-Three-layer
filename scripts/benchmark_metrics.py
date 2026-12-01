"""Metrics of a classifier from its predictions."""


def predict(probs, threshold):
    """1 (attack) for every probability above the threshold. Strictly above, as in the firewall."""
    return [int(p > threshold) for p in probs]


def _ratio(top, bottom):
    return top / bottom if bottom else None


def rates(labels, preds):
    """Counts and the six metrics for 0/1 labels and predictions (1 = attack).

    A rate whose denominator is zero is None, not 0: a slice without attacks has no recall, and reporting
    0 would read as a failure. F1 is 2tp / (2tp + fp + fn), so it is 0.0 when attacks exist and none is found."""
    if len(labels) != len(preds):
        raise ValueError("labels and predictions must have the same length")
    if any(v not in (0, 1) for v in (*labels, *preds)):
        raise ValueError("labels and predictions must be 0 or 1")
    pairs = list(zip(labels, preds))
    tp, fp = pairs.count((1, 1)), pairs.count((0, 1))
    fn, tn = pairs.count((1, 0)), pairs.count((0, 0))
    return {"n": len(pairs), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "accuracy": _ratio(tp + tn, len(pairs)), "precision": _ratio(tp, tp + fp), "recall": _ratio(tp, tp + fn),
            "f1": _ratio(2 * tp, 2 * tp + fp + fn), "fpr": _ratio(fp, fp + tn), "fnr": _ratio(fn, fn + tp)}
