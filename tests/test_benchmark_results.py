import csv

import pytest

from scripts.benchmark_results import attach_probs, mean_sd, read_predictions, select_learning_rate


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
