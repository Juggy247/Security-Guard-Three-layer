import pytest

from scripts.benchmark_metrics import predict, rates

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
