import pytest

from scripts.benchmark_runs import LEARNING_RATES, MODELS, Run, run_folder, write_result
from scripts.benchmark_stage import chosen_rates, plan, validation_f1

LOW, MID, HIGH = LEARNING_RATES


def finish(root, run, val_f1, predictions=True):
    folder = run_folder(root / "runs", *run)
    write_result(folder, {"training": {"val_f1": val_f1}})
    if predictions:
        (folder / "predictions.csv").write_text("split,row,prob\n")


def finish_grid(root, f1_by_model):
    """f1_by_model: {model: (F1 at 1e-5, F1 at 2e-5, F1 at 5e-5)}, every grid run finished with seed 0."""
    for model, f1s in f1_by_model.items():
        for lr, f1 in zip(LEARNING_RATES, f1s):
            finish(root, Run(model, lr, 0), f1)


GRID = {MODELS[0]: (0.80, 0.90, 0.85), MODELS[1]: (0.70, 0.75, 0.95), MODELS[2]: (0.99, 0.90, 0.80), MODELS[3]: (0.60, 0.65, 0.62)}


def test_nothing_finished_means_the_whole_grid_is_pending_in_order_and_no_rate_is_chosen(tmp_path):
    result = plan(tmp_path)
    assert result["stage"] == "grid" and result["chosen"] is None
    assert result["pending"] == [Run(m, lr, 0) for m in MODELS for lr in LEARNING_RATES] and len(result["pending"]) == 12


def test_a_partly_finished_grid_leaves_only_the_runs_that_are_not_finished(tmp_path):
    finish(tmp_path, Run(MODELS[0], LOW, 0), 0.8)
    finish(tmp_path, Run(MODELS[0], MID, 0), 0.9)
    result = plan(tmp_path)
    assert result["stage"] == "grid" and len(result["pending"]) == 10 and result["pending"][0] == Run(MODELS[0], HIGH, 0)


def test_a_run_with_a_result_but_no_predictions_is_not_finished(tmp_path):
    finish(tmp_path, Run(MODELS[0], LOW, 0), 0.8, predictions=False)
    assert plan(tmp_path)["pending"][0] == Run(MODELS[0], LOW, 0)


def test_runs_of_a_smoke_check_do_not_count(tmp_path):
    finish(tmp_path / "smoke", Run(MODELS[0], LOW, 0), 0.8)
    assert len(plan(tmp_path)["pending"]) == 12


def test_a_finished_grid_chooses_each_models_best_validation_rate_and_leaves_the_other_seeds(tmp_path):
    finish_grid(tmp_path, GRID)
    result = plan(tmp_path)
    assert result["stage"] == "seeds"
    assert result["chosen"] == {MODELS[0]: MID, MODELS[1]: HIGH, MODELS[2]: LOW, MODELS[3]: MID}
    assert result["pending"] == [Run(m, lr, s) for m, lr in result["chosen"].items() for s in (1, 2, 3, 4)]
    assert len(result["pending"]) == 16


def test_a_tie_between_rates_goes_to_the_smaller_one(tmp_path):
    finish_grid(tmp_path, {**GRID, MODELS[0]: (0.90, 0.90, 0.90)})
    assert plan(tmp_path)["chosen"][MODELS[0]] == LOW


def test_with_every_seed_finished_nothing_is_left(tmp_path):
    finish_grid(tmp_path, GRID)
    for run in plan(tmp_path)["pending"]:
        finish(tmp_path, run, 0.5)
    result = plan(tmp_path)
    assert result["stage"] == "done" and result["pending"] == [] and result["chosen"][MODELS[1]] == HIGH


def test_the_seed_stage_continues_where_it_stopped(tmp_path):
    finish_grid(tmp_path, GRID)
    finish(tmp_path, Run(MODELS[0], MID, 1), 0.5)
    pending = plan(tmp_path)["pending"]
    assert len(pending) == 15 and Run(MODELS[0], MID, 1) not in pending and pending[0] == Run(MODELS[0], MID, 2)


def test_the_models_and_rates_can_be_given(tmp_path):
    finish(tmp_path, Run("m", 1e-5, 0), 0.7)
    finish(tmp_path, Run("m", 3e-5, 0), 0.8)
    result = plan(tmp_path, models=("m",), lrs=(1e-5, 3e-5), seeds=(0, 1))
    assert result["chosen"] == {"m": 3e-5} and result["pending"] == [Run("m", 3e-5, 1)]


def test_the_rates_cannot_be_chosen_before_the_grid_is_finished(tmp_path):
    finish_grid(tmp_path, {MODELS[0]: (0.8, 0.9, 0.85)})
    with pytest.raises(ValueError, match="grid is not finished"):
        chosen_rates(tmp_path)


def test_a_model_without_a_defined_validation_f1_has_no_rate_to_choose(tmp_path):
    finish_grid(tmp_path, {**GRID, MODELS[3]: (None, None, None)})
    with pytest.raises(ValueError, match="no learning rate"):
        plan(tmp_path)


def test_the_validation_f1_of_a_run_is_read_from_its_result(tmp_path):
    finish(tmp_path, Run(MODELS[0], MID, 0), 0.9)
    assert validation_f1(tmp_path, Run(MODELS[0], MID, 0)) == 0.9
