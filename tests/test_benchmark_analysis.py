import json

import pytest

from scripts.benchmark_analysis import run_rows
from scripts.benchmark_results import write_predictions

VALIDATION = [{"row": 0, "label": 1, "pair_id": "v1", "source": "dolly"}, {"row": 1, "label": 0, "pair_id": "v1", "source": "dolly"},
              {"row": 2, "label": 1, "pair_id": "v2", "source": "dolly"}, {"row": 3, "label": 0, "pair_id": "v2", "source": "dolly"},
              {"row": 4, "label": 0, "pair_id": None, "source": "frames"}, {"row": 5, "label": 1, "pair_id": None, "source": "frames"}]
TEST = [{"row": 0, "label": 1, "pair_id": "t1", "source": "doc"}, {"row": 1, "label": 0, "pair_id": "t1", "source": "doc"},
        {"row": 2, "label": 1, "pair_id": "t2", "source": "doc"}, {"row": 3, "label": 0, "pair_id": "t2", "source": "doc"},
        {"row": 4, "label": 0, "pair_id": None, "source": "frames"}]


def make_run(folder, hidden=None, validation=VALIDATION, test=TEST):
    folder.mkdir(parents=True)
    hidden = hidden or {"train": [], "validation": ["v2"], "test": ["t2"]}
    (folder / "result.json").write_text(json.dumps({"training": {"hidden_pairs": hidden}}))
    probs = {("validation", r["row"]): 0.9 - 0.1 * r["row"] for r in validation}
    probs.update({("test", r["row"]): 0.5 + 0.01 * r["row"] for r in test})
    write_predictions(folder / "predictions.csv", probs)
    return folder


def test_validation_rows_leave_out_the_pairs_the_model_cannot_see_and_carry_their_probabilities(tmp_path):
    validation, test = run_rows(make_run(tmp_path / "run"), VALIDATION, TEST)
    assert [r["row"] for r in validation] == [0, 1, 4, 5]
    assert [r["prob"] for r in validation] == [0.9, 0.9 - 0.1, 0.9 - 0.4, 0.9 - 0.5]
    assert [r["visible_model"] for r in validation] == [True, True, None, None]


def test_test_rows_keep_the_hidden_pairs_flagged_so_the_blind_spot_can_be_measured(tmp_path):
    validation, test = run_rows(make_run(tmp_path / "run"), VALIDATION, TEST)
    assert [r["row"] for r in test] == [0, 1, 2, 3, 4]
    assert [r["visible_model"] for r in test] == [True, True, False, False, None]
    assert [r["prob"] for r in test] == [0.5, 0.51, 0.52, 0.53, 0.54]


def test_a_model_that_hides_nothing_keeps_every_row(tmp_path):
    validation, test = run_rows(make_run(tmp_path / "run", hidden={"train": [], "validation": [], "test": []}), VALIDATION, TEST)
    assert len(validation) == 6 and len(test) == 5 and all(r["visible_model"] in (True, None) for r in validation + test)


def test_the_rows_given_are_not_changed(tmp_path):
    before = json.dumps([VALIDATION, TEST])
    run_rows(make_run(tmp_path / "run"), VALIDATION, TEST)
    assert json.dumps([VALIDATION, TEST]) == before and "prob" not in VALIDATION[0]


def test_a_hidden_pair_that_is_not_in_the_data_is_an_error_because_the_run_and_the_data_do_not_belong_together(tmp_path):
    run = make_run(tmp_path / "run", hidden={"train": [], "validation": ["v2", "v9"], "test": []})
    with pytest.raises(ValueError, match="v9"):
        run_rows(run, VALIDATION, TEST)


def test_a_missing_prediction_is_an_error(tmp_path):
    run = make_run(tmp_path / "run")
    write_predictions(run / "predictions.csv", {("validation", r["row"]): 0.5 for r in VALIDATION})
    with pytest.raises(ValueError, match="no prediction for test row 0"):
        run_rows(run, VALIDATION, TEST)


def test_a_run_without_its_files_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        run_rows(tmp_path / "missing", VALIDATION, TEST)
