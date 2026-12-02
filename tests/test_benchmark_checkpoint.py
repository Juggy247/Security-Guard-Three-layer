import json

from scripts.benchmark_train import checkpoint_folder, kept_f1, should_replace, write_kept


def test_the_first_checkpoint_of_a_model_is_always_kept():
    assert should_replace(None, 0.5)


def test_only_a_strictly_better_validation_f1_replaces_the_kept_checkpoint():
    assert should_replace(0.90, 0.91)
    assert not should_replace(0.90, 0.90)
    assert not should_replace(0.90, 0.80)


def test_a_run_without_a_defined_f1_never_replaces_or_starts_a_checkpoint():
    assert not should_replace(None, None)
    assert not should_replace(0.9, None)


def test_each_model_has_its_own_checkpoint_folder_without_a_slash_level(tmp_path):
    assert checkpoint_folder(tmp_path, "microsoft/deberta-v3-base") == tmp_path / "checkpoints" / "microsoft--deberta-v3-base"


def test_a_model_without_a_checkpoint_has_no_kept_f1(tmp_path):
    assert kept_f1(tmp_path / "nothing") is None


def test_what_is_kept_is_recorded_with_its_run_and_read_back(tmp_path):
    write_kept(tmp_path / "ck", "roberta-base__lr2e-05__seed0", 0.9123)
    assert kept_f1(tmp_path / "ck") == 0.9123
    assert json.loads((tmp_path / "ck" / "info.json").read_text())["run_id"] == "roberta-base__lr2e-05__seed0"


def test_a_later_record_replaces_the_earlier_and_leaves_no_temporary_file(tmp_path):
    write_kept(tmp_path / "ck", "a", 0.8)
    write_kept(tmp_path / "ck", "b", 0.9)
    assert kept_f1(tmp_path / "ck") == 0.9
    assert [p.name for p in (tmp_path / "ck").iterdir()] == ["info.json"]


def test_an_unreadable_record_counts_as_no_checkpoint(tmp_path):
    (tmp_path / "ck").mkdir()
    (tmp_path / "ck" / "info.json").write_text('{"run_id": "a", "val_f')
    assert kept_f1(tmp_path / "ck") is None
