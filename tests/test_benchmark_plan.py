from scripts.benchmark_results import write_predictions
from scripts.benchmark_runs import (LEARNING_RATES, MODELS, SEEDS, grid_runs, pending, run_folder, run_id, seed_runs,
                                    write_result)


def test_the_defaults_are_the_four_models_three_learning_rates_and_five_seeds():
    assert MODELS == ("distilbert-base-uncased", "roberta-base", "microsoft/deberta-v3-base", "answerdotai/ModernBERT-base")
    assert LEARNING_RATES == (1e-5, 2e-5, 5e-5)
    assert SEEDS == (0, 1, 2, 3, 4)


def test_the_grid_is_every_learning_rate_of_every_model_with_one_seed_model_by_model():
    assert grid_runs(("a", "b"), (1e-5, 2e-5)) == [("a", 1e-5, 0), ("a", 2e-5, 0), ("b", 1e-5, 0), ("b", 2e-5, 0)]


def test_the_seed_runs_use_each_models_chosen_learning_rate():
    chosen = {"a": 2e-5, "b": 5e-5}
    assert seed_runs(chosen, (0, 1)) == [("a", 2e-5, 0), ("a", 2e-5, 1), ("b", 5e-5, 0), ("b", 5e-5, 1)]


def test_the_default_plan_has_twelve_grid_runs_and_twenty_seed_runs_with_four_shared():
    grid = grid_runs()
    seeds = seed_runs({m: 2e-5 for m in MODELS})
    assert len(grid) == 12 and len(seeds) == 20
    assert len({run_id(*r) for r in grid + seeds}) == 12 + 20 - 4      # seed 0 at the chosen rate is the grid run


def test_a_run_that_is_finished_is_not_pending_and_the_order_is_kept(tmp_path):
    runs = grid_runs(("a", "b"), (1e-5,))
    folder = run_folder(tmp_path, *runs[0])
    write_predictions(folder / "predictions.csv", {("test", 0): 0.5})
    write_result(folder, {"seed": 0})
    assert pending(runs, tmp_path) == [("b", 1e-5, 0)]
    assert pending(runs, tmp_path / "elsewhere") == runs
