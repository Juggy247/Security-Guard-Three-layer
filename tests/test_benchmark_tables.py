from scripts.benchmark_tables import cell, grid_table, main_table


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
