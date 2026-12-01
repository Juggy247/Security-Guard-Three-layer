import csv

import pytest

from scripts.benchmark_results import attach_probs, read_predictions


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
