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
    return rates_from_counts(tp=pairs.count((1, 1)), fp=pairs.count((0, 1)), tn=pairs.count((0, 0)), fn=pairs.count((1, 0)))


def rates_from_counts(tp, fp, tn, fn):
    """The same dict as rates(), from the four counts. The bootstrap adds up counts per cluster and uses this."""
    n = tp + fp + tn + fn
    return {"n": n, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "accuracy": _ratio(tp + tn, n), "precision": _ratio(tp, tp + fp), "recall": _ratio(tp, tp + fn),
            "f1": _ratio(2 * tp, 2 * tp + fp + fn), "fpr": _ratio(fp, fp + tn), "fnr": _ratio(fn, fn + tp)}


def slices(rows):
    """The rows of each slice, by name, in their original order (the same dict objects, not copies).

    Fixed slices, present even when empty so that tables line up across splits and models: all; paired
    (every attack/clean pair, documents included); passage_pairs (pairs cut from a passage); documents
    (the authored documents); unpaired; pairs_visible and pairs_hidden (both members of a pair, by this
    model's own flag: recall on pairs_hidden is the blind-spot recall). Plus one slice per source, named
    "source:<name>". The rows must carry visible_model, see apply_visibility."""
    if any("visible_model" not in r for r in rows):
        raise ValueError("rows need visible_model (see apply_visibility)")
    paired = [r for r in rows if r["pair_id"]]
    out = {"all": list(rows), "paired": paired,
           "passage_pairs": [r for r in paired if r["source"] != "doc"],
           "documents": [r for r in rows if r["source"] == "doc"],
           "unpaired": [r for r in rows if not r["pair_id"]],
           "pairs_visible": [r for r in paired if r["visible_model"] is True],
           "pairs_hidden": [r for r in paired if r["visible_model"] is False]}
    for source in sorted({r["source"] for r in rows}):
        out[f"source:{source}"] = [r for r in rows if r["source"] == source]
    return out


def sliced_rates(rows, threshold):
    """rates() of every slice at one threshold: {slice name: counts and the six metrics}.
    The rows need prob (the model's attack probability) and visible_model."""
    if any("prob" not in r for r in rows):
        raise ValueError("rows need prob (the attack probability of the model)")
    return {name: rates([r["label"] for r in part], predict([r["prob"] for r in part], threshold))
            for name, part in slices(rows).items()}
