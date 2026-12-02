import pytest

from scripts.benchmark_results import read_predictions, write_predictions

PROBS = {("test", 1): 1 / 3, ("validation", 0): 0.1, ("test", 0): 0.9999999999999999, ("validation", 2): 0.0}


def test_what_is_written_reads_back_exactly(tmp_path):
    path = write_predictions(tmp_path / "p.csv", PROBS)
    assert read_predictions(path) == PROBS


def test_rows_are_written_by_split_and_row_whatever_the_order_given(tmp_path):
    path = write_predictions(tmp_path / "p.csv", PROBS)
    assert [line.split(",")[:2] for line in path.read_text().splitlines()[1:]] == [["validation", "0"], ["validation", "2"], ["test", "0"], ["test", "1"]]


def test_a_bad_probability_or_split_writes_nothing(tmp_path):
    for bad in ({("test", 0): 1.5}, {("test", 0): float("nan")}, {("dev", 0): 0.5}):
        with pytest.raises(ValueError):
            write_predictions(tmp_path / "p.csv", bad)
    assert list(tmp_path.iterdir()) == []


def test_an_existing_file_is_replaced_completely_and_no_temporary_file_stays(tmp_path):
    write_predictions(tmp_path / "p.csv", PROBS)
    write_predictions(tmp_path / "p.csv", {("test", 0): 0.5})
    assert read_predictions(tmp_path / "p.csv") == {("test", 0): 0.5}
    assert [p.name for p in tmp_path.iterdir()] == ["p.csv"]


def test_missing_folders_on_the_way_are_created(tmp_path):
    path = write_predictions(tmp_path / "runs" / "one" / "p.csv", {("test", 0): 0.5})
    assert read_predictions(path) == {("test", 0): 0.5}
