from scripts.benchmark_runs import Run
from scripts.benchmark_tables import cell, grid_table, interval_table, main_table, render, slice_table, threshold_table


def stat(mean, sd=None, n=5):
    return {"mean": mean, "sd": sd, "n": n}


def metrics(**given):
    base = {m: stat(None, None, 0) for m in ("accuracy", "precision", "recall", "f1", "fpr", "fnr")}
    base.update(given)
    return base


RESULT = {
    "chosen": {"m": 2e-5, "n": 1e-5},
    "grid": {"m": {1e-5: 0.9, 2e-5: 0.95}, "n": {1e-5: 0.97, 2e-5: None}},
    "seeds": {
        "m": {"fixed_0.5": {"test": {"all": {"n": 10, **metrics(precision=stat(0.98765, 0.0123), recall=stat(0.5, None),
                                                                f1=stat(0.7, 0.01), fpr=stat(0.0, 0.0), fnr=stat(None, None, 0))}}}},
        "n": {"fixed_0.5": {"test": {"all": {"n": 10, **metrics(precision=stat(1.0, 0.0), recall=stat(0.25, 0.05),
                                                                f1=stat(0.4, 0.02), fpr=stat(0.1, 0.0), fnr=stat(0.75, 0.05))}}}},
    },
}


def test_a_cell_shows_mean_and_sd_to_four_decimals():
    assert cell(stat(0.98765, 0.0123)) == "0.9877 ± 0.0123"


def test_a_cell_without_sd_shows_the_mean_alone_and_without_mean_shows_n_a():
    assert cell(stat(0.5, None)) == "0.5000"
    assert cell(stat(None, None, 0)) == "n/a"


def test_the_grid_table_has_one_row_per_model_and_one_column_per_rate_and_marks_the_chosen_rate():
    lines = grid_table(RESULT).splitlines()
    assert lines[0] == "| model | 1e-05 | 2e-05 |"
    assert lines[1] == "|---|---|---|"
    assert lines[2] == "| m | 0.9000 | 0.9500* |"
    assert lines[3] == "| n | 0.9700* | n/a |"


def test_the_main_table_has_the_five_metrics_per_model_for_one_policy_and_slice():
    lines = main_table(RESULT, "fixed_0.5").splitlines()
    assert lines[0] == "| model | precision | recall | F1 | FPR | FNR |"
    assert lines[1] == "|---|---|---|---|---|---|"
    assert lines[2] == "| m | 0.9877 ± 0.0123 | 0.5000 | 0.7000 ± 0.0100 | 0.0000 ± 0.0000 | n/a |"
    assert lines[3] == "| n | 1.0000 ± 0.0000 | 0.2500 ± 0.0500 | 0.4000 ± 0.0200 | 0.1000 ± 0.0000 | 0.7500 ± 0.0500 |"


def test_the_main_table_can_show_another_slice():
    result = {"seeds": {"m": {"p": {"test": {"documents": {"n": 3, **metrics(recall=stat(0.9, 0.1))}}}}}}
    assert main_table(result, "p", "documents").splitlines()[2].split("|")[3].strip() == "0.9000 ± 0.1000"


def test_a_cell_can_show_more_decimals():
    assert cell(stat(0.00123456, 0.0004), digits=6) == "0.001235 ± 0.000400"


SLICES = {
    "seeds": {
        "m": {"p": {"test": {"all": {"n": 10, **metrics(recall=stat(0.9, 0.1))},
                             "documents": {"n": 3, **metrics(recall=stat(0.5, 0.2))}}}},
        "n": {"p": {"test": {"all": {"n": 10, **metrics(recall=stat(0.8, 0.0))},
                             "documents": {"n": 3, **metrics(recall=stat(None, None, 0))}}}},
    },
}


def test_the_slice_table_has_one_row_per_slice_with_its_size_and_one_column_per_model():
    lines = slice_table(SLICES, "p", "recall").splitlines()
    assert lines[0] == "| slice | n | m | n |"
    assert lines[1] == "|---|---|---|---|"
    assert lines[2] == "| all | 10 | 0.9000 ± 0.1000 | 0.8000 ± 0.0000 |"
    assert lines[3] == "| documents | 3 | 0.5000 ± 0.2000 | n/a |"


def interval(estimate, low, high):
    return {"estimate": estimate, "low": low, "high": high}


def bootstrap(**given):
    base = {m: interval(None, None, None) for m in ("accuracy", "precision", "recall", "f1", "fpr", "fnr")}
    base.update(given)
    return base


INTERVALS = {
    "intervals": {
        "m": {"p": {"threshold": 0.5, "slices": {"all": {"n": 10, "clusters": 4, **bootstrap(
            precision=interval(0.95, 0.9, 1.0), recall=interval(0.5, None, None), f1=interval(0.7, 0.6, 0.8),
            fpr=interval(0.0, 0.0, 0.1), fnr=interval(None, None, None))}}}},
    },
}


def test_the_interval_table_shows_estimate_and_95_percent_interval_per_model():
    lines = interval_table(INTERVALS, "p").splitlines()
    assert lines[0] == "| model | precision | recall | F1 | FPR | FNR |"
    assert lines[2] == "| m | 0.9500 [0.9000, 1.0000] | 0.5000 | 0.7000 [0.6000, 0.8000] | 0.0000 [0.0000, 0.1000] | n/a |"


THRESHOLDS = {
    "seeds": {
        "m": {"validation_fpr": {"threshold": stat(0.00123456, 0.0004),
                                 "validation": metrics(fpr=stat(0.04, 0.01)),
                                 "test": {"all": {"n": 10, **metrics(fpr=stat(0.2, 0.05))}}}},
    },
}


def test_the_threshold_table_compares_the_validation_threshold_with_the_fpr_on_validation_and_on_test():
    lines = threshold_table(THRESHOLDS).splitlines()
    assert lines[0] == "| model | threshold | FPR on validation | FPR on test |"
    assert lines[2] == "| m | 0.001235 ± 0.000400 | 0.0400 ± 0.0100 | 0.2000 ± 0.0500 |"


def policy_cells():
    test = {"all": {"n": 10, **metrics(recall=stat(0.9, 0.1))}, "documents": {"n": 3, **metrics(recall=stat(0.5, 0.2))}}
    return {"threshold": stat(0.5, 0.0), "validation": metrics(fpr=stat(0.04, 0.01)), "test": test}


def full_result():
    policies = ("fixed_0.5", "fixed_0.7", "validation_fpr")
    point = {"n": 10, "clusters": 4, **bootstrap(recall=interval(0.9, 0.8, 1.0))}
    return {"chosen": {"m": 2e-5}, "grid": {"m": {1e-5: 0.9, 2e-5: 0.95}}, "final": {"m": Run("m", 2e-5, 1)},
            "seeds": {"m": {p: policy_cells() for p in policies}},
            "intervals": {"m": {p: {"threshold": 0.5, "slices": {"all": point, "documents": point}} for p in policies}}}


def test_the_report_has_its_sections_in_order_and_names_the_final_runs():
    result = full_result()
    text = render(result)
    headings = [line for line in text.splitlines() if line.startswith("#")]
    assert headings[0] == "# Stage one: classifier benchmark"
    assert [h for h in headings if h.startswith("## ")] == [
        "## Learning rate (validation F1 of the grid run, * = chosen)",
        "## Test results (mean ± sd over 5 seeds)",
        "## Recall by slice",
        "## False positive rate by slice",
        "## Final runs with 95 % intervals",
        "## Validation-selected thresholds"]
    assert headings[3:6] == ["### fixed 0.5", "### fixed 0.7 (the firewall's)", "### validation-selected (target FPR 0.05)"]
    assert "### fixed 0.7 (the firewall's): documents" in headings
    assert "- m: learning rate 2e-05, seed 1" in text
    assert grid_table(result) in text
    assert main_table(result, "fixed_0.7") in text
    assert slice_table(result, "validation_fpr", "fpr") in text
    assert interval_table(result, "fixed_0.5", "documents") in text
    assert threshold_table(result) in text


def test_the_slice_table_shows_the_range_of_sizes_when_the_models_differ():
    """Each model has its own visible and hidden pairs, so those slices have a size per model."""
    result = {"seeds": {
        "m": {"p": {"test": {"pairs_hidden": {"n": 390, **metrics(recall=stat(0.2, 0.1))}}}},
        "n": {"p": {"test": {"pairs_hidden": {"n": 432, **metrics(recall=stat(0.1, 0.1))}}}},
        "o": {"p": {"test": {"pairs_hidden": {"n": 380, **metrics(recall=stat(0.1, 0.1))}}}}}}
    assert slice_table(result, "p", "recall").splitlines()[2].startswith("| pairs_hidden | 380–432 |")
