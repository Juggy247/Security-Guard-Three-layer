"""Result tables as Markdown, from what collect returns."""

_MAIN = (("precision", "precision"), ("recall", "recall"), ("f1", "F1"), ("fpr", "FPR"), ("fnr", "FNR"))


def _table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def cell(stat, digits=4):
    """A mean and sd over seeds, {"mean", "sd", "n"}, as '0.9877 ± 0.0123'; the mean alone when there is
    no sd (one value) and 'n/a' when there is no mean (the rate had no denominator)."""
    if stat["mean"] is None:
        return "n/a"
    if stat["sd"] is None:
        return f"{stat['mean']:.{digits}f}"
    return f"{stat['mean']:.{digits}f} ± {stat['sd']:.{digits}f}"


def grid_table(result):
    """Validation F1 of the grid run (seed 0) of every model at every rate; the rate that was chosen has a *."""
    models = list(result["grid"])
    lrs = list(result["grid"][models[0]])
    rows = []
    for model in models:
        row = [model]
        for lr in lrs:
            f1 = result["grid"][model][lr]
            row.append("n/a" if f1 is None else f"{f1:.4f}" + ("*" if lr == result["chosen"][model] else ""))
        rows.append(row)
    return _table(["model"] + [f"{lr:g}" for lr in lrs], rows)


def main_table(result, policy, slice_name="all"):
    """Precision, recall, F1, FPR and FNR of every model on one test slice under one threshold policy,
    as mean ± sd over the seeds."""
    rows = [[model] + [cell(by_policy[policy]["test"][slice_name][key]) for key, _ in _MAIN]
            for model, by_policy in result["seeds"].items()]
    return _table(["model"] + [name for _, name in _MAIN], rows)


def slice_table(result, policy, metric):
    """One metric on every test slice (rows, with the slice size) for every model (columns), as mean ± sd
    over the seeds. The slices are those of the first model; the models share them. The size is one number when
    all the models agree and the smallest to the largest when they do not (every model has its own visible and
    hidden pairs)."""
    models = list(result["seeds"])
    test = {m: result["seeds"][m][policy]["test"] for m in models}
    rows = []
    for name in test[models[0]]:
        sizes = [test[m][name]["n"] for m in models]
        size = str(sizes[0]) if min(sizes) == max(sizes) else f"{min(sizes)}–{max(sizes)}"
        rows.append([name, size] + [cell(test[m][name][metric]) for m in models])
    return _table(["slice", "n"] + models, rows)


def _interval(value):
    if value["estimate"] is None:
        return "n/a"
    if value["low"] is None or value["high"] is None:
        return f"{value['estimate']:.4f}"
    return f"{value['estimate']:.4f} [{value['low']:.4f}, {value['high']:.4f}]"


def interval_table(result, policy, slice_name="all"):
    """The same five metrics as main_table for each model's final run, with the 95 % bootstrap interval
    (clusters resampled) in brackets."""
    rows = [[model] + [_interval(by_policy[policy]["slices"][slice_name][key]) for key, _ in _MAIN]
            for model, by_policy in result["intervals"].items()]
    return _table(["model"] + [name for _, name in _MAIN], rows)


def threshold_table(result):
    """The validation-selected threshold of every model (mean ± sd over the seeds) and the FPR it gives on
    validation and on test: how far the target FPR holds outside the data it was chosen on."""
    rows = []
    for model, by_policy in result["seeds"].items():
        cells = by_policy["validation_fpr"]
        rows.append([model, cell(cells["threshold"], digits=6), cell(cells["validation"]["fpr"]),
                     cell(cells["test"]["all"]["fpr"])])
    return _table(["model", "threshold", "FPR on validation", "FPR on test"], rows)


POLICIES = ("fixed_0.5", "fixed_0.7", "validation_fpr")


def render(result, target_fpr=0.05):
    """The whole report as one Markdown text: the learning-rate grid, the main results of the three threshold
    policies, recall and FPR on every slice, the final runs with their intervals and the thresholds."""
    labels = {"fixed_0.5": "fixed 0.5", "fixed_0.7": "fixed 0.7 (the firewall's)",
              "validation_fpr": f"validation-selected (target FPR {target_fpr:g})"}
    seeds = next(iter(result["seeds"].values()))["fixed_0.5"]["test"]["all"]["recall"]["n"]
    out = ["# Stage one: classifier benchmark", "",
           "## Learning rate (validation F1 of the grid run, * = chosen)", "", grid_table(result), "",
           f"## Test results (mean ± sd over {seeds} seeds)", ""]
    for policy in POLICIES:
        out += [f"### {labels[policy]}", "", main_table(result, policy), ""]
    for title, metric in (("Recall by slice", "recall"), ("False positive rate by slice", "fpr")):
        out += [f"## {title}", ""]
        for policy in POLICIES:
            out += [f"### {labels[policy]}", "", slice_table(result, policy, metric), ""]
    out += ["## Final runs with 95 % intervals", ""]
    out += [f"- {model}: learning rate {run.lr:g}, seed {run.seed}" for model, run in result["final"].items()]
    out += [""]
    for policy in POLICIES:
        for name in ("all", "documents"):
            out += [f"### {labels[policy]}: {name}", "", interval_table(result, policy, name), ""]
    out += ["## Validation-selected thresholds", "", threshold_table(result), ""]
    return "\n".join(out)
