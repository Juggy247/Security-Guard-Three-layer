"""Reading what a benchmark run predicted and joining it to the data."""
import csv
import os
from bisect import bisect_right
from pathlib import Path

from scripts.benchmark_bootstrap import METRICS
from scripts.benchmark_metrics import predict, rates, sliced_rates
from scripts.tokenizer_audit import SPLITS

COLUMNS = ["split", "row", "prob"]


def read_predictions(path):
    """{(split, row): probability of attack} from a prediction file with the columns split,row,prob.

    `row` is the position of the row in the frozen CSV of that split (what load_split calls row). The file
    is checked strictly, because a silently wrong join would be a wrong result: other columns, an unknown
    split, a repeated row or a probability outside 0..1 (nan too) are errors."""
    probs = {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"the columns must be {COLUMNS}, not {reader.fieldnames}")
        for line in reader:
            split, row, prob = line["split"], int(line["row"]), float(line["prob"])
            if split not in SPLITS:
                raise ValueError(f"unknown split {split!r}")
            if not 0 <= prob <= 1:
                raise ValueError(f"probability {prob} of {split} row {row} is not between 0 and 1")
            if (split, row) in probs:
                raise ValueError(f"{split} row {row} appears twice")
            probs[(split, row)] = prob
    return probs


def attach_probs(rows, probs, split):
    """The rows of one split with prob added (new dicts). Every row needs a prediction and every
    prediction of this split needs a row; predictions of other splits are ignored."""
    known = {r["row"] for r in rows}
    unknown = sorted(row for (s, row) in probs if s == split and row not in known)
    if unknown:
        raise ValueError(f"{split}: prediction for unknown row {unknown[0]}")
    out = []
    for r in rows:
        if (split, r["row"]) not in probs:
            raise ValueError(f"no prediction for {split} row {r['row']}")
        out.append({**r, "prob": probs[(split, r["row"])]})
    return out


def mean_sd(values):
    """Mean and sample standard deviation (n - 1) over seeds, leaving out None (a rate that had no
    denominator in that run). n says how many values were used; sd needs at least two."""
    v = [x for x in values if x is not None]
    if not v:
        return {"mean": None, "sd": None, "n": 0}
    mean = sum(v) / len(v)
    sd = (sum((x - mean) ** 2 for x in v) / (len(v) - 1)) ** 0.5 if len(v) > 1 else None
    return {"mean": mean, "sd": sd, "n": len(v)}


def select_learning_rate(f1_by_lr):
    """The learning rate with the highest validation F1 (at threshold 0.5), from {lr: F1}. A tie goes to the
    smaller rate; a rate whose F1 is None is skipped. Validation only: the test split plays no part here."""
    scored = {lr: f1 for lr, f1 in f1_by_lr.items() if f1 is not None}
    if not scored:
        raise ValueError("no learning rate has a defined validation F1")
    return min(scored, key=lambda lr: (-scored[lr], lr))


def threshold_for_fpr(rows, target_fpr):
    """The lowest threshold at which at most target_fpr of the benign rows are blocked, as a probability that
    occurs among the benign rows (a prompt is blocked when its probability is above the threshold, as in the
    firewall). Lowest, because that keeps the most recall. Give it validation rows only; the threshold is then
    applied to test unchanged."""
    if not 0 <= target_fpr <= 1:
        raise ValueError("target_fpr must be between 0 and 1")
    benign = sorted(r["prob"] for r in rows if r["label"] == 0)
    if not benign:
        raise ValueError("no benign rows to set the threshold on")
    for p in benign:
        if (len(benign) - bisect_right(benign, p)) / len(benign) <= target_fpr:
            return p


def evaluate_run(validation_rows, test_rows, target_fpr=0.05):
    """One run under the three threshold policies: fixed 0.5, fixed 0.7 (the firewall's) and the lowest
    validation threshold within target_fpr. For each policy: the threshold, the rates on validation at that
    threshold (to see how far test is from them) and the rates of every slice on test. Both lists need prob;
    the test rows also need what sliced_rates needs. The same function serves all four models."""
    thresholds = {"fixed_0.5": 0.5, "fixed_0.7": 0.7, "validation_fpr": threshold_for_fpr(validation_rows, target_fpr)}
    labels, probs = [r["label"] for r in validation_rows], [r["prob"] for r in validation_rows]
    return {name: {"threshold": t, "validation": rates(labels, predict(probs, t)), "test": sliced_rates(test_rows, t)}
            for name, t in thresholds.items()}


def summarize_runs(runs):
    """The runs of one model (the seeds), each an evaluate_run result, as mean and sd per policy: the threshold,
    the validation rates and, for every test slice, its size and its six metrics. Runs of different models or
    on different rows would give slices of different sizes, which is an error."""
    if not runs:
        raise ValueError("no runs to summarise")
    out = {}
    for policy in runs[0]:
        cells = [run[policy] for run in runs]
        test = {}
        for name in cells[0]["test"]:
            sizes = {c["test"][name]["n"] for c in cells}
            if len(sizes) > 1:
                raise ValueError(f"the runs disagree on the size of slice {name}: {sorted(sizes)}")
            test[name] = {"n": sizes.pop(), **{m: mean_sd([c["test"][name][m] for c in cells]) for m in METRICS}}
        out[policy] = {"threshold": mean_sd([c["threshold"] for c in cells]),
                       "validation": {m: mean_sd([c["validation"][m] for c in cells]) for m in METRICS},
                       "test": test}
    return out


def write_predictions(path, probs):
    """Write {(split, row): probability} as a prediction file that read_predictions accepts, ordered by split and
    row. The probabilities are written with repr, so they read back exactly. The file appears only when it is
    complete (written beside it, then renamed), so a run that crashes cannot leave a half file that looks finished."""
    for (split, row), prob in probs.items():
        if split not in SPLITS:
            raise ValueError(f"unknown split {split!r}")
        if not 0 <= prob <= 1:
            raise ValueError(f"probability {prob} of {split} row {row} is not between 0 and 1")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        for (split, row), prob in sorted(probs.items(), key=lambda item: (SPLITS.index(item[0][0]), item[0][1])):
            writer.writerow([split, row, repr(float(prob))])
    os.replace(temporary, path)
    return path
