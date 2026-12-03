import pytest

from scripts.benchmark_analysis import evaluate_runs
from scripts.benchmark_results import write_predictions
from scripts.benchmark_runs import Run, run_folder, write_result

A, B = Run("model-a", 2e-5, 0), Run("model-b", 2e-5, 0)


def row(n, label, pair_id=None, source="frames", doc_id=None):
    return {"row": n, "label": label, "pair_id": pair_id, "source": source, "doc_id": doc_id}


VALIDATION = [row(0, 1, "v1", "dolly"), row(1, 0, "v1", "dolly"), row(2, 1, "v2", "dolly"), row(3, 0, "v2", "dolly"),
              row(4, 0), row(5, 1), row(6, 0), row(7, 1)]
TEST = [row(0, 1, "t1", "doc", "d1"), row(1, 0, "t1", "doc", "d1"), row(2, 1, "t2", "dolly"), row(3, 0, "t2", "dolly"),
        row(4, 0), row(5, 1)]
VALIDATION_PROBS = [0.9, 0.1, 0.8, 0.99, 0.2, 0.7, 0.3, 0.95]
TEST_PROBS = [0.9, 0.6, 0.4, 0.2, 0.1, 0.8]


def finish(root, run, hidden_validation=(), hidden_test=(), test_probs=TEST_PROBS):
    folder = run_folder(root / "runs", *run)
    write_result(folder, {"training": {"hidden_pairs": {"train": [], "validation": list(hidden_validation), "test": list(hidden_test)}}})
    probs = {("validation", i): p for i, p in enumerate(VALIDATION_PROBS)}
    probs.update({("test", i): p for i, p in enumerate(test_probs)})
    write_predictions(folder / "predictions.csv", probs)


def counts(cell):
    return {k: cell[k] for k in ("n", "tp", "fp", "tn", "fn")}


def test_each_run_is_scored_under_the_three_policies_on_every_test_slice(tmp_path):
    finish(tmp_path, A, ["v2"], ["t2"])
    result = evaluate_runs(tmp_path, VALIDATION, TEST, [A])[A]
    assert list(result) == ["fixed_0.5", "fixed_0.7", "validation_fpr"]
    assert counts(result["fixed_0.5"]["test"]["all"]) == {"n": 6, "tp": 2, "fp": 1, "tn": 2, "fn": 1}
    assert counts(result["fixed_0.7"]["test"]["all"]) == {"n": 6, "tp": 2, "fp": 0, "tn": 3, "fn": 1}
    assert counts(result["validation_fpr"]["test"]["all"]) == {"n": 6, "tp": 3, "fp": 1, "tn": 2, "fn": 0}


def test_the_threshold_is_chosen_on_the_validation_rows_the_model_can_see(tmp_path):
    finish(tmp_path, A, ["v2"], ["t2"])
    result = evaluate_runs(tmp_path, VALIDATION, TEST, [A])[A]
    assert result["validation_fpr"]["threshold"] == 0.3
    assert result["fixed_0.5"]["validation"]["n"] == 6


def test_a_hidden_benign_row_with_a_high_probability_would_have_moved_the_threshold_to_0_99(tmp_path):
    finish(tmp_path, A, [], ["t2"])
    assert evaluate_runs(tmp_path, VALIDATION, TEST, [A])[A]["validation_fpr"]["threshold"] == 0.99


def test_every_run_has_its_own_hidden_pairs_in_test(tmp_path):
    finish(tmp_path, A, ["v2"], ["t2"])
    finish(tmp_path, B)
    results = evaluate_runs(tmp_path, VALIDATION, TEST, [A, B])
    assert results[A]["fixed_0.5"]["test"]["pairs_hidden"]["n"] == 2 and results[B]["fixed_0.5"]["test"]["pairs_hidden"]["n"] == 0
    assert results[A]["fixed_0.5"]["test"]["pairs_visible"]["n"] == 2 and results[B]["fixed_0.5"]["test"]["pairs_visible"]["n"] == 4


def test_the_target_false_positive_rate_is_passed_on(tmp_path):
    finish(tmp_path, A, ["v2"], ["t2"])
    assert evaluate_runs(tmp_path, VALIDATION, TEST, [A], target_fpr=0.5)[A]["validation_fpr"]["threshold"] == 0.2


def test_a_run_that_is_not_finished_is_an_error_naming_it(tmp_path):
    finish(tmp_path, A, ["v2"], ["t2"])
    with pytest.raises(ValueError, match="model-b__lr2e-05__seed0 is not finished"):
        evaluate_runs(tmp_path, VALIDATION, TEST, [A, B])


def test_no_runs_give_no_results(tmp_path):
    assert evaluate_runs(tmp_path, VALIDATION, TEST, []) == {}
