import json

import pytest

from scripts.benchmark_results import write_predictions
from scripts.benchmark_runs import is_finished, run_folder, run_id, write_result


def test_a_run_id_names_the_model_the_learning_rate_and_the_seed():
    assert run_id("distilbert-base-uncased", 2e-5, 0) == "distilbert-base-uncased__lr2e-05__seed0"


def test_a_slash_in_a_model_name_cannot_make_a_folder_level():
    assert run_id("microsoft/deberta-v3-base", 3e-5, 4) == "microsoft--deberta-v3-base__lr3e-05__seed4"


def test_different_runs_have_different_ids():
    ids = {run_id(m, lr, s) for m in ("a", "b") for lr in (2e-5, 3e-5) for s in (0, 1)}
    assert len(ids) == 8


def test_the_run_folder_is_inside_the_results_root(tmp_path):
    assert run_folder(tmp_path, "roberta-base", 2e-5, 1) == tmp_path / "roberta-base__lr2e-05__seed1"


def done(folder):
    write_predictions(folder / "predictions.csv", {("test", 0): 0.5})
    write_result(folder, {"seed": 0})


def test_a_folder_that_does_not_exist_is_not_finished(tmp_path):
    assert not is_finished(tmp_path / "nothing")


def test_predictions_alone_are_not_finished(tmp_path):
    write_predictions(tmp_path / "predictions.csv", {("test", 0): 0.5})
    assert not is_finished(tmp_path)


def test_a_result_without_predictions_is_not_finished(tmp_path):
    write_result(tmp_path, {"seed": 0})
    assert not is_finished(tmp_path)


def test_predictions_and_a_result_make_a_finished_run(tmp_path):
    done(tmp_path)
    assert is_finished(tmp_path)


def test_a_half_written_result_is_not_finished(tmp_path):
    write_predictions(tmp_path / "predictions.csv", {("test", 0): 0.5})
    (tmp_path / "result.json").write_text('{"seed": 0, "lr"')
    assert not is_finished(tmp_path)


def test_a_result_is_written_as_json_without_leaving_a_temporary_file(tmp_path):
    path = write_result(tmp_path / "run", {"seed": 3, "lr": 2e-05, "gpu": None})
    assert json.loads(path.read_text()) == {"seed": 3, "lr": 2e-05, "gpu": None}
    assert [p.name for p in path.parent.iterdir()] == ["result.json"]


def test_a_record_that_is_not_json_writes_nothing(tmp_path):
    with pytest.raises(TypeError):
        write_result(tmp_path / "run", {"seed": object()})
    assert not (tmp_path / "run" / "result.json").exists()
