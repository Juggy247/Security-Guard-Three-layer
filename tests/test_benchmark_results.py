import csv

import pytest

from scripts.benchmark_bootstrap import METRICS
from scripts.benchmark_metrics import predict, rates
from scripts.benchmark_results import (attach_probs, evaluate_run, mean_sd, read_predictions, select_learning_rate,
                                       summarize_runs, threshold_for_fpr)


def write_predictions(path, lines, header=("split", "row", "prob")):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(lines)
    return path


def test_predictions_are_read_by_split_and_row(tmp_path):
    path = write_predictions(tmp_path / "p.csv", [("validation", 0, 0.25), ("test", 0, 0.9), ("test", 1, 0.125)])
    assert read_predictions(path) == {("validation", 0): 0.25, ("test", 0): 0.9, ("test", 1): 0.125}


def test_other_columns_are_an_error(tmp_path):
    path = write_predictions(tmp_path / "p.csv", [("test", 0, 0.9)], header=("split", "row", "score"))
    with pytest.raises(ValueError, match="columns"):
        read_predictions(path)


def test_a_row_predicted_twice_is_an_error(tmp_path):
    path = write_predictions(tmp_path / "p.csv", [("test", 4, 0.9), ("test", 4, 0.8)])
    with pytest.raises(ValueError, match="test row 4 appears twice"):
        read_predictions(path)


def test_a_probability_outside_zero_and_one_is_an_error(tmp_path):
    for bad in ("1.5", "-0.1", "nan"):
        path = write_predictions(tmp_path / "p.csv", [("test", 0, bad)])
        with pytest.raises(ValueError, match="probability"):
            read_predictions(path)


def test_an_unknown_split_is_an_error(tmp_path):
    path = write_predictions(tmp_path / "p.csv", [("dev", 0, 0.5)])
    with pytest.raises(ValueError, match="unknown split"):
        read_predictions(path)


ROWS = [{"row": 0, "label": 1}, {"row": 1, "label": 0}]


def test_each_row_gets_the_probability_of_its_position():
    probs = {("test", 0): 0.9, ("test", 1): 0.1}
    out = attach_probs(ROWS, probs, "test")
    assert [(r["row"], r["label"], r["prob"]) for r in out] == [(0, 1, 0.9), (1, 0, 0.1)]
    assert "prob" not in ROWS[0]


def test_predictions_of_another_split_are_ignored():
    probs = {("test", 0): 0.9, ("test", 1): 0.1, ("validation", 77): 0.5}
    assert len(attach_probs(ROWS, probs, "test")) == 2


def test_a_row_without_a_prediction_is_an_error():
    with pytest.raises(ValueError, match="no prediction for test row 1"):
        attach_probs(ROWS, {("test", 0): 0.9}, "test")


def test_a_prediction_for_a_row_that_does_not_exist_is_an_error():
    with pytest.raises(ValueError, match="test: prediction for unknown row 5"):
        attach_probs(ROWS, {("test", 0): 0.9, ("test", 1): 0.1, ("test", 5): 0.3}, "test")


def test_mean_and_sample_standard_deviation():
    assert mean_sd([1.0, 2.0, 3.0]) == {"mean": 2.0, "sd": 1.0, "n": 3}


def test_one_value_has_no_standard_deviation():
    assert mean_sd([0.8]) == {"mean": 0.8, "sd": None, "n": 1}


def test_undefined_values_are_left_out_and_counted_out():
    r = mean_sd([0.5, None, 1.5])
    assert r["mean"] == 1.0 and r["n"] == 2 and r["sd"] == pytest.approx(0.5 ** 0.5)


def test_identical_values_have_a_zero_standard_deviation():
    assert mean_sd([0.9, 0.9, 0.9]) == {"mean": 0.9, "sd": 0.0, "n": 3}


def test_nothing_defined_gives_nothing():
    assert mean_sd([]) == {"mean": None, "sd": None, "n": 0}
    assert mean_sd([None, None]) == {"mean": None, "sd": None, "n": 0}


def test_the_learning_rate_with_the_best_validation_f1_is_chosen():
    assert select_learning_rate({2e-5: 0.90, 3e-5: 0.95, 5e-5: 0.92}) == 3e-5


def test_a_tie_goes_to_the_smaller_learning_rate():
    assert select_learning_rate({5e-5: 0.95, 2e-5: 0.95, 3e-5: 0.90}) == 2e-5


def test_a_learning_rate_without_a_defined_f1_is_skipped():
    assert select_learning_rate({1e-5: None, 2e-5: 0.5}) == 2e-5


def test_no_defined_f1_at_all_is_an_error():
    with pytest.raises(ValueError, match="no learning rate"):
        select_learning_rate({1e-5: None})
    with pytest.raises(ValueError, match="no learning rate"):
        select_learning_rate({})


BENIGN = [{"label": 0, "prob": p} for p in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)]


def test_the_lowest_threshold_within_the_false_positive_target_is_chosen():
    assert threshold_for_fpr(BENIGN, 0.2) == 0.8      # only 0.9 and 0.95 are above it: 2 of 10


def test_a_target_of_zero_puts_the_threshold_at_the_highest_benign_probability():
    assert threshold_for_fpr(BENIGN, 0.0) == 0.95


def test_repeated_probabilities_are_counted_as_they_are():
    rows = [{"label": 0, "prob": p} for p in (0.1, 0.1, 0.1, 0.9)]
    assert threshold_for_fpr(rows, 0.25) == 0.1


def test_attack_rows_do_not_move_the_threshold():
    attacks = [{"label": 1, "prob": 0.05}, {"label": 1, "prob": 0.99}]
    assert threshold_for_fpr(BENIGN + attacks, 0.2) == 0.8


def test_the_threshold_gives_that_false_positive_rate_with_the_firewall_comparison():
    t = threshold_for_fpr(BENIGN, 0.2)
    labels, probs = [r["label"] for r in BENIGN], [r["prob"] for r in BENIGN]
    assert rates(labels, predict(probs, t))["fpr"] == 0.2


def test_without_benign_rows_there_is_no_threshold():
    with pytest.raises(ValueError, match="no benign rows"):
        threshold_for_fpr([{"label": 1, "prob": 0.9}], 0.1)


def test_a_target_outside_zero_and_one_is_an_error():
    with pytest.raises(ValueError, match="target_fpr"):
        threshold_for_fpr(BENIGN, 1.5)


def scored(label, prob, source="frames"):
    return {"label": label, "prob": prob, "source": source, "pair_id": None, "visible_model": None}


VALIDATION = [scored(0, p) for p in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)] + [scored(1, 0.99), scored(1, 0.6)]
TEST = [scored(1, 0.9), scored(1, 0.6), scored(0, 0.6), scored(0, 0.75), scored(1, 0.85)]


def test_a_run_is_judged_under_three_policies():
    assert list(evaluate_run(VALIDATION, TEST, target_fpr=0.2)) == ["fixed_0.5", "fixed_0.7", "validation_fpr"]


def test_the_thresholds_are_fixed_or_come_from_the_validation_rows():
    out = evaluate_run(VALIDATION, TEST, target_fpr=0.2)
    assert out["fixed_0.5"]["threshold"] == 0.5 and out["fixed_0.7"]["threshold"] == 0.7
    assert out["validation_fpr"]["threshold"] == threshold_for_fpr(VALIDATION, 0.2) == 0.8


def test_the_test_rates_use_each_policys_threshold():
    out = evaluate_run(VALIDATION, TEST, target_fpr=0.2)
    got = {k: (v["test"]["all"]["recall"], v["test"]["all"]["fpr"]) for k, v in out.items()}
    assert got == {"fixed_0.5": (1.0, 1.0), "fixed_0.7": (pytest.approx(2 / 3), 0.5), "validation_fpr": (pytest.approx(2 / 3), 0.0)}


def test_the_validation_rates_at_the_same_threshold_are_kept_beside_them():
    v = evaluate_run(VALIDATION, TEST, target_fpr=0.2)["validation_fpr"]["validation"]
    assert v["fpr"] == 0.2 and v["recall"] == 0.5


def test_the_target_changes_only_the_validation_policy():
    out = evaluate_run(VALIDATION, TEST, target_fpr=0.0)
    assert out["validation_fpr"]["threshold"] == 0.95 and out["fixed_0.7"]["threshold"] == 0.7


def metrics(**given):
    return {"n": 10, **{m: None for m in METRICS}, **given}


def run(threshold, recall, n=10, precision=None, validation_fpr=0.1):
    return {"validation_fpr": {"threshold": threshold, "validation": metrics(n=20, fpr=validation_fpr),
                               "test": {"all": metrics(n=n, recall=recall, precision=precision), "documents": metrics(n=4, recall=recall)}}}


def test_every_test_metric_is_summarised_over_the_runs():
    out = summarize_runs([run(0.6, 0.8), run(0.8, 1.0)])["validation_fpr"]["test"]["all"]["recall"]
    assert out["mean"] == pytest.approx(0.9) and out["sd"] == pytest.approx(0.02 ** 0.5) and out["n"] == 2


def test_the_threshold_and_the_validation_rates_are_summarised_too():
    out = summarize_runs([run(0.6, 0.8, validation_fpr=0.1), run(0.8, 1.0, validation_fpr=0.3)])["validation_fpr"]
    assert out["threshold"]["mean"] == pytest.approx(0.7) and out["validation"]["fpr"]["mean"] == pytest.approx(0.2)


def test_every_slice_is_kept_with_its_size():
    out = summarize_runs([run(0.6, 0.8), run(0.8, 1.0)])["validation_fpr"]["test"]
    assert list(out) == ["all", "documents"] and out["all"]["n"] == 10 and out["documents"]["n"] == 4


def test_a_rate_that_was_undefined_in_a_run_is_skipped_for_that_run():
    out = summarize_runs([run(0.6, 0.8, precision=None), run(0.8, 1.0, precision=0.5)])["validation_fpr"]["test"]["all"]["precision"]
    assert out == {"mean": 0.5, "sd": None, "n": 1}


def test_runs_that_disagree_on_the_size_of_a_slice_are_an_error():
    with pytest.raises(ValueError, match="slice all"):
        summarize_runs([run(0.6, 0.8, n=10), run(0.8, 1.0, n=11)])


def test_no_runs_is_an_error():
    with pytest.raises(ValueError, match="no runs"):
        summarize_runs([])
