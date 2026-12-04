import pytest

from scripts.benchmark_analysis import collect
from scripts.benchmark_results import write_predictions
from scripts.benchmark_runs import Run, run_folder, write_result

MODELS, LRS, SEEDS = ("m", "n"), (1e-5, 2e-5), (0, 1)


def row(n, label, pair_id=None, source="frames", doc_id=None):
    return {"row": n, "label": label, "pair_id": pair_id, "source": source, "doc_id": doc_id}


VALIDATION = [row(0, 1, "v1", "dolly"), row(1, 0, "v1", "dolly"), row(2, 1, "v2", "dolly"), row(3, 0, "v2", "dolly"),
              row(4, 0), row(5, 1), row(6, 0), row(7, 1)]
TEST = [row(0, 1, "t1", "doc", "d1"), row(1, 0, "t1", "doc", "d1"), row(2, 1, "t2", "dolly"), row(3, 0, "t2", "dolly"),
        row(4, 0), row(5, 1)]
VALIDATION_PROBS = [0.9, 0.1, 0.8, 0.99, 0.2, 0.7, 0.3, 0.95]
IMPERFECT = [0.9, 0.6, 0.4, 0.2, 0.1, 0.8]      # at 0.5: tp 2, fp 1, tn 2, fn 1, F1 = 4/6
PERFECT = [0.9, 0.1, 0.8, 0.2, 0.1, 0.8]        # at 0.5: F1 = 1


def finish(root, run, val_f1, test_probs):
    folder = run_folder(root / "runs", *run)
    write_result(folder, {"training": {"val_f1": val_f1, "hidden_pairs": {"train": [], "validation": ["v2"], "test": ["t2"]}}})
    probs = {("validation", i): p for i, p in enumerate(VALIDATION_PROBS)}
    probs.update({("test", i): p for i, p in enumerate(test_probs)})
    write_predictions(folder / "predictions.csv", probs)


@pytest.fixture
def root(tmp_path):
    """Model m: rate 2e-5 chosen, its seed 1 (perfect on test) is the final run. Model n: rate 1e-5 chosen, its grid run is final."""
    for model, f1s in (("m", (0.90, 0.95)), ("n", (0.97, 0.93))):
        for lr, f1 in zip(LRS, f1s):
            finish(tmp_path, Run(model, lr, 0), f1, IMPERFECT)
    finish(tmp_path, Run("m", 2e-5, 1), 0.96, PERFECT)
    finish(tmp_path, Run("n", 1e-5, 1), 0.95, PERFECT)
    return tmp_path


def run(root, **kwargs):
    return collect(root, VALIDATION, TEST, MODELS, LRS, SEEDS, n_boot=50, **kwargs)


def test_the_rate_and_the_final_run_of_each_model_come_from_validation(root):
    out = run(root)
    assert out["chosen"] == {"m": 2e-5, "n": 1e-5}
    assert out["final"] == {"m": Run("m", 2e-5, 1), "n": Run("n", 1e-5, 0)}


def test_the_grid_is_the_validation_f1_of_every_rate_at_seed_0(root):
    assert run(root)["grid"] == {"m": {1e-5: 0.90, 2e-5: 0.95}, "n": {1e-5: 0.97, 2e-5: 0.93}}


def test_the_seeds_are_summarised_at_the_chosen_rate_for_every_policy_and_slice(root):
    f1 = run(root)["seeds"]["m"]["fixed_0.5"]["test"]["all"]["f1"]
    assert f1["n"] == 2 and f1["mean"] == pytest.approx((4 / 6 + 1) / 2) and f1["sd"] == pytest.approx((1 - 4 / 6) / 2 ** 0.5)


def test_the_intervals_belong_to_the_final_run_not_to_the_seed_average(root):
    out = run(root)["intervals"]
    cell = out["m"]["fixed_0.5"]
    assert cell["threshold"] == 0.5 and cell["slices"]["all"]["n"] == 6 and cell["slices"]["all"]["f1"]["estimate"] == 1.0
    assert out["n"]["fixed_0.5"]["slices"]["all"]["f1"]["estimate"] == pytest.approx(4 / 6)


def test_every_policy_has_its_own_threshold_and_intervals(root):
    cells = run(root)["intervals"]["m"]
    assert list(cells) == ["fixed_0.5", "fixed_0.7", "validation_fpr"]
    assert [cells[p]["threshold"] for p in cells][:2] == [0.5, 0.7] and cells["validation_fpr"]["threshold"] == 0.3
    assert all(set(c["slices"]["all"]) >= {"n", "clusters", "f1", "fpr"} for c in cells.values())


def test_the_same_seed_gives_the_same_intervals(root):
    assert run(root)["intervals"] == run(root)["intervals"]


def test_the_target_false_positive_rate_is_passed_on(root):
    assert run(root, target_fpr=0.5)["intervals"]["m"]["validation_fpr"]["threshold"] == 0.2


def test_an_unfinished_run_is_an_error(tmp_path):
    finish(tmp_path, Run("m", 1e-5, 0), 0.9, IMPERFECT)
    with pytest.raises(ValueError, match="grid is not finished"):
        collect(tmp_path, VALIDATION, TEST, MODELS, LRS, SEEDS, n_boot=50)
