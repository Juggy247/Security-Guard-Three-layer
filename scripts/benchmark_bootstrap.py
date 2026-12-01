"""Confidence intervals that resample clusters of rows, not single rows."""
import random
from collections import defaultdict

from scripts.benchmark_metrics import rates_from_counts, sliced_rates, slices

METRICS = ("accuracy", "precision", "recall", "f1", "fpr", "fnr")
_CELL = {(1, 1): 0, (0, 1): 1, (0, 0): 2, (1, 0): 3}      # tp, fp, tn, fn


def cluster_key(row):
    """Rows that belong together are resampled together: all pairs of one authored document, else both
    members of a pair, else the row alone. Rows of one cluster share a passage or a document, so counting
    them as independent would make the intervals too narrow."""
    if row.get("doc_id"):
        return ("doc", row["doc_id"])
    if row.get("pair_id"):
        return ("pair", row["pair_id"])
    return ("row", row["row"])


def _percentile(sorted_values, p):
    k = (len(sorted_values) - 1) * p
    low = int(k)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (k - low)


def bootstrap_rates(rows, threshold, n_boot=1000, seed=0, level=0.95):
    """Per slice: n, number of clusters and, for each of the six metrics, the estimate with a percentile
    interval from n_boot resamples of the slice's own clusters (with replacement, as many as it has).

    Counts are added up per cluster once, so a resample is a sum. A resample in which a rate has no
    denominator (no attack drawn, say) is skipped for that rate. The seed is combined with the slice name,
    so a slice gives the same interval whichever other slices exist. The rows need what sliced_rates needs,
    plus row (and doc_id / pair_id where they exist)."""
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    point, out, alpha = sliced_rates(rows, threshold), {}, (1 - level) / 2
    for name, part in slices(rows).items():
        counts = defaultdict(lambda: [0, 0, 0, 0])
        for r in part:
            counts[cluster_key(r)][_CELL[(r["label"], int(r["prob"] > threshold))]] += 1
        keys = sorted(counts)
        samples = {m: [] for m in METRICS}
        rng = random.Random(f"{seed}|{name}")
        for _ in range(n_boot if keys else 0):
            tp = fp = tn = fn = 0
            for key in rng.choices(keys, k=len(keys)):
                c = counts[key]
                tp, fp, tn, fn = tp + c[0], fp + c[1], tn + c[2], fn + c[3]
            drawn = rates_from_counts(tp, fp, tn, fn)
            for m in METRICS:
                if drawn[m] is not None:
                    samples[m].append(drawn[m])
        out[name] = {"n": point[name]["n"], "clusters": len(keys)}
        for m in METRICS:
            values = sorted(samples[m])
            out[name][m] = {"estimate": point[name][m], "low": _percentile(values, alpha) if values else None,
                            "high": _percentile(values, 1 - alpha) if values else None}
    return out
