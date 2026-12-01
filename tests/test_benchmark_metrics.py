import pytest

from scripts.benchmark_metrics import predict, rates, rates_from_counts, sliced_rates, slices

LABELS = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
PREDS = [1, 1, 0, 0, 1, 0, 0, 0, 0, 0]          # tp 2, fn 2, fp 1, tn 5


def test_a_prompt_is_blocked_only_above_the_threshold():
    assert predict([0.5, 0.7, 0.71, 0.2], 0.7) == [0, 0, 1, 0]


def test_the_counts_are_returned_with_the_rates():
    r = rates(LABELS, PREDS)
    assert (r["n"], r["tp"], r["fn"], r["fp"], r["tn"]) == (10, 2, 2, 1, 5)


def test_the_six_metrics():
    r = rates(LABELS, PREDS)
    assert r["accuracy"] == pytest.approx(0.7)
    assert r["precision"] == pytest.approx(2 / 3)
    assert r["recall"] == pytest.approx(0.5)
    assert r["f1"] == pytest.approx(4 / 7)
    assert r["fpr"] == pytest.approx(1 / 6)
    assert r["fnr"] == pytest.approx(0.5)


def test_a_rate_without_a_denominator_is_none_not_zero():
    only_benign = rates([0, 0], [0, 1])
    assert only_benign["recall"] is None and only_benign["fnr"] is None and only_benign["fpr"] == pytest.approx(0.5)
    only_attacks = rates([1, 1], [1, 0])
    assert only_attacks["fpr"] is None and only_attacks["recall"] == pytest.approx(0.5)


def test_nothing_predicted_as_attack_gives_no_precision_but_a_zero_f1():
    r = rates([1, 0], [0, 0])
    assert r["precision"] is None and r["recall"] == 0.0 and r["f1"] == 0.0 and r["fpr"] == 0.0


def test_no_rows_gives_none_everywhere():
    r = rates([], [])
    assert r["n"] == 0 and all(r[k] is None for k in ("accuracy", "precision", "recall", "f1", "fpr", "fnr"))


def test_labels_and_predictions_of_different_length_are_an_error():
    with pytest.raises(ValueError, match="same length"):
        rates([1, 0], [1])


def test_only_zero_and_one_are_accepted():
    with pytest.raises(ValueError, match="0 or 1"):
        rates([1, 2], [1, 0])


def row(name, source, pair_id, label, visible):
    return {"name": name, "source": source, "pair_id": pair_id, "label": label, "visible_model": visible}


ROWS = [row("d1", "dolly", "p1", 1, True), row("d0", "dolly", "p1", 0, True),
        row("a1", "alpaca", "p2", 1, False), row("a0", "alpaca", "p2", 0, False),
        row("x1", "doc", "p3", 1, True), row("x0", "doc", "p3", 0, True),
        row("f1", "frames", None, 1, None), row("f0", "v1", None, 0, None)]


def names(rows):
    return [r["name"] for r in rows]


def test_all_is_every_row_in_the_original_order():
    assert names(slices(ROWS)["all"]) == ["d1", "d0", "a1", "a0", "x1", "x0", "f1", "f0"]


def test_paired_and_unpaired_split_the_rows_without_overlap():
    s = slices(ROWS)
    assert names(s["paired"]) == ["d1", "d0", "a1", "a0", "x1", "x0"]
    assert names(s["unpaired"]) == ["f1", "f0"]


def test_documents_are_separate_from_the_pairs_made_of_passages():
    s = slices(ROWS)
    assert names(s["documents"]) == ["x1", "x0"]
    assert names(s["passage_pairs"]) == ["d1", "d0", "a1", "a0"]


def test_a_pair_is_visible_or_hidden_for_both_of_its_members():
    s = slices(ROWS)
    assert names(s["pairs_visible"]) == ["d1", "d0", "x1", "x0"]
    assert names(s["pairs_hidden"]) == ["a1", "a0"]


def test_every_source_has_its_own_slice():
    s = slices(ROWS)
    assert names(s["source:dolly"]) == ["d1", "d0"] and names(s["source:v1"]) == ["f0"]
    assert sorted(k for k in s if k.startswith("source:")) == ["source:alpaca", "source:doc", "source:dolly", "source:frames", "source:v1"]


def test_the_fixed_slices_exist_even_when_empty():
    s = slices([row("f1", "frames", None, 1, None)])
    assert s["documents"] == [] and s["pairs_hidden"] == [] and s["passage_pairs"] == []


def test_rows_without_the_model_visibility_flag_are_an_error():
    with pytest.raises(ValueError, match="visible_model"):
        slices([{"source": "frames", "pair_id": None, "label": 1}])


PROBS = {"d1": 0.9, "d0": 0.1, "a1": 0.3, "a0": 0.3, "x1": 0.8, "x0": 0.6, "f1": 0.95, "f0": 0.05}
SCORED = [{**r, "prob": PROBS[r["name"]]} for r in ROWS]


def test_every_slice_gets_its_rates():
    out = sliced_rates(SCORED, 0.7)
    assert list(out) == list(slices(SCORED)) and out["all"]["n"] == 8


def test_the_rates_follow_the_slices():
    out = sliced_rates(SCORED, 0.7)
    assert out["all"]["recall"] == pytest.approx(0.75) and out["all"]["fpr"] == 0.0
    assert out["pairs_hidden"]["n"] == 2 and out["pairs_hidden"]["recall"] == 0.0
    assert out["documents"]["recall"] == 1.0 and out["documents"]["fpr"] == 0.0


def test_the_threshold_decides_and_a_probability_equal_to_it_is_not_blocked():
    assert sliced_rates(SCORED, 0.5)["documents"]["fpr"] == 1.0
    assert sliced_rates(SCORED, 0.8)["documents"]["recall"] == 0.0


def test_a_slice_without_rows_has_no_rates():
    out = sliced_rates([r for r in SCORED if r["source"] != "doc"], 0.7)
    assert out["documents"]["n"] == 0 and out["documents"]["recall"] is None


def test_rows_without_a_probability_are_an_error():
    with pytest.raises(ValueError, match="prob"):
        sliced_rates(ROWS, 0.7)


def test_rates_from_counts_agree_with_rates_from_rows():
    assert rates_from_counts(tp=2, fp=1, tn=5, fn=2) == rates(LABELS, PREDS)


def test_rates_from_zero_counts_are_none():
    r = rates_from_counts(tp=0, fp=0, tn=0, fn=0)
    assert r["n"] == 0 and all(r[k] is None for k in ("accuracy", "precision", "recall", "f1", "fpr", "fnr"))
