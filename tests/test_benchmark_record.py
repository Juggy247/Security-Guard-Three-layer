import json
from importlib import metadata

from scripts.benchmark_runs import LIBRARIES, Run, library_versions, run_record

MANIFEST = {"commit": "026fe6d467", "dirty": False,
            "files": {"dataset_v2_train.csv": {"sha256": "aaa", "bytes": 1, "rows": 2}, "report.json": {"sha256": "bbb", "bytes": 3}}}


def record(**given):
    args = {"run": Run("roberta-base", 2e-5, 3), "code_commit": "14eaacf", "manifest": MANIFEST,
            "libraries": {"torch": "2.14.1"}, "gpu": "Tesla T4", "training": {"max_length": 128, "dropped_pairs": {"train": 14}}}
    return run_record(**{**args, **given})


def test_the_installed_version_of_a_library_is_read_and_a_missing_one_is_none():
    assert library_versions(("pytest", "no-such-package-xyz")) == {"pytest": metadata.version("pytest"), "no-such-package-xyz": None}


def test_the_libraries_that_matter_are_listed():
    assert {"torch", "transformers", "tokenizers", "numpy"} <= set(LIBRARIES)


def test_the_record_names_the_model_the_learning_rate_and_the_seed():
    r = record()
    assert (r["model"], r["lr"], r["seed"]) == ("roberta-base", 2e-5, 3)


def test_the_record_ties_the_run_to_the_code_and_to_the_exact_dataset_files():
    r = record()
    assert r["code_commit"] == "14eaacf" and r["dataset_commit"] == "026fe6d467" and r["dataset_dirty"] is False
    assert r["dataset_sha256"] == {"dataset_v2_train.csv": "aaa", "report.json": "bbb"}


def test_libraries_gpu_and_training_settings_are_kept_as_given():
    r = record()
    assert r["libraries"] == {"torch": "2.14.1"} and r["gpu"] == "Tesla T4"
    assert r["training"] == {"max_length": 128, "dropped_pairs": {"train": 14}}


def test_a_run_without_a_gpu_is_recorded_as_none():
    assert record(gpu=None)["gpu"] is None


def test_the_record_can_be_written_as_json():
    assert json.loads(json.dumps(record()))["model"] == "roberta-base"
