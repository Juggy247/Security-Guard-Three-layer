"""Result tables as Markdown, from what collect returns."""

_MAIN = (("precision", "precision"), ("recall", "recall"), ("f1", "F1"), ("fpr", "FPR"), ("fnr", "FNR"))


def _table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def cell(stat):
    """A mean and sd over seeds, {"mean", "sd", "n"}, as '0.9877 ± 0.0123'; the mean alone when there is
    no sd (one value) and 'n/a' when there is no mean (the rate had no denominator)."""
    if stat["mean"] is None:
        return "n/a"
    if stat["sd"] is None:
        return f"{stat['mean']:.4f}"
    return f"{stat['mean']:.4f} ± {stat['sd']:.4f}"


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
