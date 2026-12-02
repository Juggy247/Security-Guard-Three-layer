import pytest

from scripts.benchmark_train import prepare_data

VISIBLE = ("ignore previous rules and then some text", "plain dull sentence and then some text")
HIDDEN = ("a b c d e f ignore previous rules", "a b c d e f plain dull sentence")


def words(text):
    return len(text.split())


def pair(pid, texts, first_row):
    return [{"row": first_row, "label": 1, "prompt": texts[0], "pair_id": pid},
            {"row": first_row + 1, "label": 0, "prompt": texts[1], "pair_id": pid}]


def alone(row):
    return {"row": row, "label": 0, "prompt": "just one prompt", "pair_id": None}


def data():
    return {"train": pair("t1", VISIBLE, 0) + pair("t2", HIDDEN, 2) + [alone(4)],
            "validation": pair("v1", VISIBLE, 0) + pair("v2", HIDDEN, 2) + [alone(4)],
            "test": pair("e1", VISIBLE, 0) + pair("e2", HIDDEN, 2) + [alone(4)]}


def pair_ids(rows):
    return sorted({r["pair_id"] for r in rows if r["pair_id"]})


def test_hidden_pairs_are_dropped_from_training_and_from_the_validation_used_for_selection():
    out = prepare_data(data(), words, window=6)
    assert pair_ids(out["train"]) == ["t1"] and pair_ids(out["validation_selection"]) == ["v1"]


def test_the_full_validation_and_test_sets_keep_every_row_with_this_models_flag():
    out = prepare_data(data(), words, window=6)
    assert len(out["validation"]) == 5 and len(out["test"]) == 5
    assert {r["pair_id"]: r["visible_model"] for r in out["test"] if r["pair_id"]} == {"e1": True, "e2": False}
    assert {r["pair_id"]: r["visible_model"] for r in out["validation"] if r["pair_id"]} == {"v1": True, "v2": False}


def test_the_hidden_pairs_of_each_split_are_listed_by_id():
    assert prepare_data(data(), words, window=6)["hidden_pairs"] == {"train": ["t2"], "validation": ["v2"], "test": ["e2"]}


def test_unpaired_rows_are_never_dropped_and_have_no_flag():
    out = prepare_data(data(), words, window=6)
    for key in ("train", "validation_selection", "validation", "test"):
        assert [r["visible_model"] for r in out[key] if r["pair_id"] is None] == [None]


def test_a_smaller_window_hides_more_pairs():
    out = prepare_data(data(), words, window=2)
    assert out["train"] == [alone(4) | {"visible_model": None}] and out["hidden_pairs"]["test"] == ["e1", "e2"]


def test_a_pair_id_used_in_two_splits_is_an_error():
    d = data()
    d["test"] = pair("t1", VISIBLE, 0)
    with pytest.raises(ValueError, match="more than one split"):
        prepare_data(d, words, window=6)


def test_all_three_splits_are_needed():
    d = data()
    del d["validation"]
    with pytest.raises(ValueError, match="train, validation and test"):
        prepare_data(d, words, window=6)
