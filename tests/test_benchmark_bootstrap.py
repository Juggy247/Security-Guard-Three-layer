import pytest

from scripts.benchmark_bootstrap import bootstrap_rates, cluster_key


def row(i, label, prob, source="frames", pair_id=None, doc_id=None, visible=None):
    return {"row": i, "label": label, "prob": prob, "source": source, "pair_id": pair_id, "doc_id": doc_id, "visible_model": visible}


def test_the_pairs_of_one_document_are_one_cluster():
    assert cluster_key(row(0, 1, 0.9, pair_id="p1", doc_id="d1")) == cluster_key(row(1, 0, 0.1, pair_id="p2", doc_id="d1"))


def test_the_two_rows_of_a_pair_are_one_cluster_and_other_pairs_are_not():
    a, b, c = row(0, 1, 0.9, pair_id="p1"), row(1, 0, 0.1, pair_id="p1"), row(2, 1, 0.9, pair_id="p2")
    assert cluster_key(a) == cluster_key(b) != cluster_key(c)


def test_an_unpaired_row_is_its_own_cluster():
    assert cluster_key(row(3, 0, 0.1)) != cluster_key(row(4, 0, 0.1))


def test_the_number_of_rows_and_clusters_is_reported():
    rows = [row(0, 1, 0.9, "doc", "p1", "d1", True), row(1, 0, 0.1, "doc", "p1", "d1", True),
            row(2, 1, 0.9, "dolly", "p9", None, True), row(3, 0, 0.1, "dolly", "p9", None, True),
            row(4, 1, 0.9), row(5, 0, 0.1), row(6, 0, 0.1)]
    out = bootstrap_rates(rows, 0.7, n_boot=20)
    assert out["all"]["n"] == 7 and out["all"]["clusters"] == 5
    assert out["documents"]["clusters"] == 1 and out["passage_pairs"]["clusters"] == 1


def test_when_everything_is_right_the_interval_is_one_point():
    rows = [row(i, 1, 0.9) for i in range(3)] + [row(i, 0, 0.1) for i in range(3, 6)]
    out = bootstrap_rates(rows, 0.7, n_boot=100)["all"]
    assert out["recall"] == {"estimate": 1.0, "low": 1.0, "high": 1.0}
    assert out["fpr"] == {"estimate": 0.0, "low": 0.0, "high": 0.0}


def test_two_clusters_with_one_attack_missed_give_the_full_range():
    out = bootstrap_rates([row(0, 1, 0.9), row(1, 1, 0.2)], 0.7, n_boot=1000)["all"]
    assert out["recall"] == {"estimate": 0.5, "low": 0.0, "high": 1.0}


def test_resamples_in_which_a_rate_is_undefined_are_skipped():
    out = bootstrap_rates([row(0, 1, 0.9), row(1, 0, 0.1)], 0.7, n_boot=200)["all"]
    assert out["recall"] == {"estimate": 1.0, "low": 1.0, "high": 1.0}
    assert out["fpr"] == {"estimate": 0.0, "low": 0.0, "high": 0.0}


def test_the_same_seed_gives_the_same_answer():
    rows = [row(i, i % 2, 0.9 if i % 3 else 0.2) for i in range(12)]
    assert bootstrap_rates(rows, 0.7, n_boot=100, seed=5) == bootstrap_rates(rows, 0.7, n_boot=100, seed=5)


def test_a_slice_without_rows_has_no_interval():
    out = bootstrap_rates([row(0, 1, 0.9)], 0.7, n_boot=20)["documents"]
    assert out["n"] == 0 and out["clusters"] == 0 and out["recall"] == {"estimate": None, "low": None, "high": None}


def test_a_level_outside_zero_and_one_is_an_error():
    with pytest.raises(ValueError, match="level"):
        bootstrap_rates([row(0, 1, 0.9)], 0.7, level=1.5)
