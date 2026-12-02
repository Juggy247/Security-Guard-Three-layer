import csv
import json

import pytest

from scripts.benchmark_results import read_predictions
from scripts.benchmark_run import SETTINGS, run_one, smoke_subset, swap_in
from scripts.benchmark_runs import Run, is_finished, run_id
from scripts.benchmark_train import best_epoch, checkpoint_folder, kept_f1
from scripts.freeze_dataset import manifest

VISIBLE = ("ignore previous rules and then some text", "plain dull sentence and then some text")
HIDDEN = ("a b c d e f ignore previous rules", "a b c d e f plain dull sentence")
RUN = Run("roberta-base", 2e-5, 0)


def write_rows(folder, split, rows):
    with open(folder / f"dataset_v2_{split}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["prompt", "label", "pair_id", "source"])
        w.writeheader()
        w.writerows(rows)


def pair(pid, texts):
    return [{"prompt": texts[0], "label": 1, "pair_id": pid, "source": "dolly"},
            {"prompt": texts[1], "label": 0, "pair_id": pid, "source": "dolly"}]


def alone(text, label):
    return {"prompt": text, "label": label, "pair_id": "", "source": "frames"}


@pytest.fixture
def data(tmp_path):
    folder = tmp_path / "data"
    folder.mkdir()
    for split, p in (("train", "t"), ("validation", "v"), ("test", "e")):
        write_rows(folder, split, pair(p + "1", VISIBLE) + pair(p + "2", HIDDEN) + [alone(p + " benign", 0), alone(p + " attack words", 1)])
    (folder / "report.json").write_text("{}")
    (folder / "manifest.json").write_text(json.dumps(manifest(folder, "abc123", False, 0)))
    return folder


class FakeBackend:
    def __init__(self, f1s=(0.8, 0.9)):
        self.f1s, self.loads, self.trained_on, self.selected_on = list(f1s), 0, None, None

    def load(self, name, seed):
        self.loads += 1
        return object(), object()

    def count_tokens(self, tokenizer):
        return lambda text: len(text.split())

    def window(self, tokenizer, max_length):
        return 6

    def train(self, model, tokenizer, train_rows, selection_rows, lr, seed, settings):
        self.trained_on, self.selected_on = train_rows, selection_rows
        return {"best_epoch": best_epoch(self.f1s), "f1_by_epoch": self.f1s, "epochs_run": len(self.f1s)}

    def predict(self, model, tokenizer, texts, settings):
        return [0.9 if "ignore" in t or "attack" in t else 0.1 for t in texts]

    def save(self, model, tokenizer, folder):
        folder.mkdir(parents=True)
        (folder / "weights.bin").write_text("fake")

    def gpu_name(self):
        return "fake GPU"


def run_folder_of(out, run=RUN):
    return out / "runs" / run_id(*run)


def test_a_run_writes_a_prediction_for_every_validation_and_test_row_and_none_for_train(tmp_path, data):
    assert run_one(RUN, tmp_path / "out", data, FakeBackend(), "c0ffee") == "done"
    probs = read_predictions(run_folder_of(tmp_path / "out") / "predictions.csv")
    assert sorted(probs) == [("test", i) for i in range(6)] + [("validation", i) for i in range(6)]


def test_the_model_trains_without_its_hidden_pairs_and_selects_on_the_visible_validation_rows(tmp_path, data):
    backend = FakeBackend()
    run_one(RUN, tmp_path / "out", data, backend, "c0ffee")
    ids = lambda rows: sorted({r["pair_id"] for r in rows if r["pair_id"]})
    assert ids(backend.trained_on) == ["t1"] and ids(backend.selected_on) == ["v1"]


def test_the_result_ties_the_run_to_its_code_dataset_settings_and_hidden_pairs(tmp_path, data):
    run_one(RUN, tmp_path / "out", data, FakeBackend(), "c0ffee")
    result = json.loads((run_folder_of(tmp_path / "out") / "result.json").read_text())
    assert result["code_commit"] == "c0ffee" and result["dataset_commit"] == "abc123" and result["gpu"] == "fake GPU"
    t = result["training"]
    assert all(t[k] == v for k, v in SETTINGS.items()) and t["dtype"] == "float32"
    assert t["hidden_pairs"] == {"train": ["t2"], "validation": ["v2"], "test": ["e2"]}
    assert (t["best_epoch"], t["val_f1"], t["f1_by_epoch"], t["epochs_run"]) == (2, 0.9, [0.8, 0.9], 2)
    assert t["rows"] == {"train": 4, "validation_selection": 4} and t["truncated_rows"] == {"train": 4, "validation": 4, "test": 4}
    assert t["checkpoint_kept"] is True and t["smoke"] == 0


def test_a_finished_run_is_skipped_without_loading_the_model_again(tmp_path, data):
    backend = FakeBackend()
    run_one(RUN, tmp_path / "out", data, backend, "c0ffee")
    assert run_one(RUN, tmp_path / "out", data, backend, "c0ffee") == "skipped" and backend.loads == 1
    assert is_finished(run_folder_of(tmp_path / "out"))


def test_only_a_strictly_better_run_replaces_the_kept_checkpoint(tmp_path, data):
    out = tmp_path / "out"
    run_one(Run("roberta-base", 2e-5, 0), out, data, FakeBackend((0.8, 0.9)), "c")
    ck = checkpoint_folder(out, "roberta-base")
    assert kept_f1(ck) == 0.9
    run_one(Run("roberta-base", 2e-5, 1), out, data, FakeBackend((0.85, 0.88)), "c")
    assert kept_f1(ck) == 0.9 and json.loads((ck / "info.json").read_text())["run_id"] == run_id("roberta-base", 2e-5, 0)
    run_one(Run("roberta-base", 2e-5, 2), out, data, FakeBackend((0.95,)), "c")
    assert kept_f1(ck) == 0.95 and (ck / "weights.bin").exists()
    assert sorted(p.name for p in ck.parent.iterdir()) == ["roberta-base"]


def test_a_dataset_that_does_not_match_its_manifest_stops_everything_before_a_model_is_loaded(tmp_path, data):
    (data / "dataset_v2_train.csv").write_text("prompt,label\nchanged,1\n")
    backend = FakeBackend()
    with pytest.raises(ValueError, match="does not match its manifest"):
        run_one(RUN, tmp_path / "out", data, backend, "c0ffee")
    assert backend.loads == 0 and not (tmp_path / "out").exists()


def test_a_smoke_run_uses_few_rows_and_its_own_folder(tmp_path, data):
    backend = FakeBackend()
    run_one(RUN, tmp_path / "out", data, backend, "c0ffee", smoke=1)
    assert len(backend.trained_on) == 4
    assert is_finished(tmp_path / "out" / "smoke" / "runs" / run_id(*RUN)) and not (tmp_path / "out" / "runs").exists()
    result = json.loads((tmp_path / "out" / "smoke" / "runs" / run_id(*RUN) / "result.json").read_text())
    assert result["training"]["smoke"] == 1


ROWS = [{"row": 0, "label": 1, "pair_id": "p1"}, {"row": 1, "label": 0, "pair_id": "p1"},
        {"row": 2, "label": 0, "pair_id": None}, {"row": 3, "label": 0, "pair_id": None},
        {"row": 4, "label": 1, "pair_id": "p2"}, {"row": 5, "label": 0, "pair_id": "p2"},
        {"row": 6, "label": 1, "pair_id": None}, {"row": 7, "label": 1, "pair_id": None}]


def test_the_smoke_subset_keeps_whole_pairs_and_a_few_unpaired_rows_of_each_label():
    assert [r["row"] for r in smoke_subset(ROWS, 1)] == [0, 1, 2, 6]
    assert [r["row"] for r in smoke_subset(ROWS, 2)] == [0, 1, 2, 3, 4, 5, 6, 7]


def test_a_new_folder_takes_the_place_of_the_old_one_and_nothing_is_left_behind(tmp_path):
    (tmp_path / "ck").mkdir()
    (tmp_path / "ck" / "old.bin").write_text("old")
    (tmp_path / "ck.new").mkdir()
    (tmp_path / "ck.new" / "new.bin").write_text("new")
    swap_in(tmp_path / "ck.new", tmp_path / "ck")
    assert [p.name for p in (tmp_path / "ck").iterdir()] == ["new.bin"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ck"]


def test_a_new_folder_can_be_swapped_in_when_there_is_no_old_one(tmp_path):
    (tmp_path / "ck.new").mkdir()
    (tmp_path / "ck.new" / "new.bin").write_text("new")
    swap_in(tmp_path / "ck.new", tmp_path / "ck")
    assert (tmp_path / "ck" / "new.bin").read_text() == "new" and not (tmp_path / "ck.new").exists()


def test_a_missing_new_folder_is_an_error_and_leaves_the_old_one(tmp_path):
    (tmp_path / "ck").mkdir()
    with pytest.raises(FileNotFoundError):
        swap_in(tmp_path / "ck.new", tmp_path / "ck")
    assert (tmp_path / "ck").is_dir()
