import pytest

from scripts.benchmark_runs import Run, run_folder, write_result
from scripts.benchmark_stage import final_runs

MODELS, LRS, SEEDS = ("m", "n"), (1e-5, 2e-5), (0, 1, 2)


def finish(root, run, val_f1):
    folder = run_folder(root / "runs", *run)
    write_result(folder, {"training": {"val_f1": val_f1}})
    (folder / "predictions.csv").write_text("split,row,prob\n")


def finish_all(root, grid, seeds):
    """grid: {(model, lr): F1 of seed 0}; seeds: {(model, seed): F1 at the model's chosen rate, seed 0 excluded}."""
    for (model, lr), f1 in grid.items():
        finish(root, Run(model, lr, 0), f1)
    chosen = {m: max((lr for (mm, lr) in grid if mm == m), key=lambda lr: (grid[(m, lr)], -lr)) for m in MODELS}
    for (model, seed), f1 in seeds.items():
        finish(root, Run(model, chosen[model], seed), f1)


GRID = {("m", 1e-5): 0.90, ("m", 2e-5): 0.95, ("n", 1e-5): 0.97, ("n", 2e-5): 0.93}
SEED_F1 = {("m", 1): 0.96, ("m", 2): 0.94, ("n", 1): 0.97, ("n", 2): 0.95}


def test_the_final_run_of_a_model_is_its_best_run_on_validation_over_every_rate_and_seed(tmp_path):
    finish_all(tmp_path, GRID, SEED_F1)
    assert final_runs(tmp_path, MODELS, LRS, SEEDS)["m"] == Run("m", 2e-5, 1)


def test_a_tie_goes_to_the_earlier_run_which_is_the_grid_run_before_the_seed_runs(tmp_path):
    finish_all(tmp_path, GRID, SEED_F1)
    assert final_runs(tmp_path, MODELS, LRS, SEEDS)["n"] == Run("n", 1e-5, 0)


def test_between_seeds_a_tie_goes_to_the_lower_seed(tmp_path):
    finish_all(tmp_path, GRID, {**SEED_F1, ("m", 1): 0.96, ("m", 2): 0.96})
    assert final_runs(tmp_path, MODELS, LRS, SEEDS)["m"] == Run("m", 2e-5, 1)


def test_the_result_has_one_run_for_each_model_in_the_order_of_the_models(tmp_path):
    finish_all(tmp_path, GRID, SEED_F1)
    assert list(final_runs(tmp_path, MODELS, LRS, SEEDS)) == ["m", "n"]


def test_the_final_run_is_a_grid_run_when_no_seed_run_beats_it(tmp_path):
    finish_all(tmp_path, {**GRID, ("m", 1e-5): 0.99, ("m", 2e-5): 0.98}, {("m", 1): 0.97, ("m", 2): 0.96, ("n", 1): 0.9, ("n", 2): 0.9})
    assert final_runs(tmp_path, MODELS, LRS, SEEDS)["m"] == Run("m", 1e-5, 0)


def test_a_seed_run_that_is_not_finished_is_an_error_because_the_final_run_is_chosen_among_all(tmp_path):
    finish_all(tmp_path, GRID, {k: v for k, v in SEED_F1.items() if k != ("m", 2)})
    with pytest.raises(ValueError, match="not finished"):
        final_runs(tmp_path, MODELS, LRS, SEEDS)


def test_a_model_without_a_defined_validation_f1_has_no_final_run(tmp_path):
    finish_all(tmp_path, {**GRID, ("n", 1e-5): None, ("n", 2e-5): None}, {})
    with pytest.raises(ValueError, match="no learning rate"):
        final_runs(tmp_path, MODELS, LRS, (0,))
